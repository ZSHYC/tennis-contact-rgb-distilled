"""Use the native ball trajectory to reject poorly supported event peaks."""

import numpy as np
import torch
from torch import nn

from .evaluation import decode_events


CONTEXT_RADIUS = .8
FIT_RADIUS = .1


def readout():
    return nn.Sequential(
        nn.Linear(35, 48), nn.SiLU(),
        nn.Linear(48, 24), nn.SiLU(),
        nn.Linear(24, 2),
    )


def _fit_line(design, points, weights):
    root = np.sqrt(weights)
    coefficients = np.linalg.lstsq(
        design * root[:, None], points * root[:, None], rcond=None,
    )[0]
    error = np.sum(weights[:, None] * (points - design @ coefficients) ** 2) / weights.sum()
    return coefficients, error


def _geometry(times, positions, quality, frames):
    support = np.zeros((len(frames), 4))
    motion = np.zeros((len(frames), 5))
    for i, frame in enumerate(frames):
        center = times[frame]
        first = np.searchsorted(times, center - FIT_RADIUS - 1e-9)
        last = np.searchsorted(times, center + FIT_RADIUS + 1e-9, side="right")
        left, right = np.arange(first, frame), np.arange(frame + 1, last)
        if len(left) < 2 or len(right) < 2:
            continue
        slots = np.r_[left, right]
        lag = (times[slots] - center) / FIT_RADIUS
        design = np.column_stack((np.ones(len(slots)), lag))
        points, weights = positions[slots], quality[slots] ** 2
        split = len(left)
        before, _ = _fit_line(design[:split], points[:split], weights[:split])
        after, _ = _fit_line(design[split:], points[split:], weights[split:])
        _, line_error = _fit_line(design, points, weights)
        _, bend_error = _fit_line(
            np.column_stack((design, np.maximum(lag, 0))), points, weights,
        )
        incoming, outgoing = before[1], after[1]
        norm = np.linalg.norm(incoming) * np.linalg.norm(outgoing)
        cosine = np.clip(incoming @ outgoing / norm, -1, 1) if norm > 1e-6 else 1.
        support[i] = (
            quality[left].mean(), quality[right].mean(),
            lag[split - 1] - lag[0], lag[-1] - lag[split],
        )
        motion[i] = (
            np.log1p(np.sqrt(max(0., line_error - bend_error) / (1 + bend_error))),
            np.log1p(np.linalg.norm(outgoing - incoming)),
            np.log1p(max(0., min(incoming[1], -outgoing[1]))),
            -np.log1p(np.linalg.norm(before[0] - after[0])),
            1 - cosine,
        )
    return support, motion


def candidate_features(times, scores, positions, cues, calibration, peaks, originals):
    cues = cues.astype(np.float64)
    confidence = cues[:, (0, 3)].clip(1e-5, 1 - 1e-5)
    cues[:, (0, 3)] = np.log(confidence / (1 - confidence))
    mean = np.asarray(calibration["mean"])[:4]
    scale = np.asarray(calibration["scale"])[:4]
    weights = np.asarray(calibration["weights"])
    quality_logit = weights[0] + ((cues - mean) / scale) @ weights[1:5]
    quality = (1 / (1 + np.exp(-quality_logit.clip(-700, 700)))).clip(min=1e-5)

    windows = []
    references = []
    for column, kind in enumerate(("hit", "bounce")):
        group = [e for e in peaks if e["event_type"] == kind]
        centers = [e["frame_number"] for e in group]
        center_times = times[centers]
        references.append(np.array([
            times[e["frame_number"]] for e in originals if e["event_type"] == kind
        ]))
        bounds = np.r_[-np.inf, (center_times[1:] + center_times[:-1]) / 2, np.inf]
        for i, event in enumerate(group):
            center = center_times[i]
            low = max(bounds[i], center - FIT_RADIUS - 1e-9)
            high = min(bounds[i + 1], center + FIT_RADIUS + 1e-9)
            first, last = np.searchsorted(times, [low, high])
            windows.append((event, column, np.arange(first, last)))

    frames_needed = np.unique(np.concatenate([window[2] for window in windows]))
    support, motion = _geometry(times, positions[:, :2] * (1280., 720.), quality, frames_needed)
    gate = np.sqrt(support[:, 0] * support[:, 1])
    vectors = []
    for event, column, frames in sorted(windows, key=lambda row: (row[0]["frame_number"], row[0]["event_type"])):
        frame = event["frame_number"]
        t = times[frame]
        k = np.searchsorted(frames_needed, frame)
        near = np.searchsorted(frames_needed, frames[np.abs(times[frames] - t) <= .05 + 1e-9])
        local = scores[frames, column].astype(np.float64).clip(1e-6, 1 - 1e-6)
        logits = np.log(local / (1 - local))
        peak = logits[np.searchsorted(frames, frame)]
        start, stop = np.searchsorted(times, [t - CONTEXT_RADIUS, t + CONTEXT_RADIUS])
        left, right = np.searchsorted(times, [t - .28, t + .28])
        context = scores[start:stop]
        left_score = scores[start:left].max(axis=0) if left > start else np.zeros(2)
        right_score = scores[right:stop].max(axis=0) if stop > right else np.zeros(2)
        gaps = []
        for ref in references:
            before, after = ref[ref < t - 1e-7], ref[ref > t + 1e-7]
            gaps.extend((min(1., t - before[-1]) if len(before) else 1.,
                         min(1., after[0] - t) if len(after) else 1.))
        vectors.append(np.r_[
            peak, scores[frame, 1 - column], column, peak - logits.min(),
            left_score, right_score, gaps, cues[frame], support[k],
            gate[k], gate[near].max(), context[:, column].mean(), context[:, 1 - column].mean(),
            motion[k], (motion[near] * gate[near, None]).max(axis=0),
        ])
    return np.asarray(vectors, dtype=np.float32)


class EventCalibration:
    def __init__(self, data):
        self.members = [readout().eval() for _ in data["members"]]
        for model, weights in zip(self.members, data["members"], strict=True):
            model.load_state_dict(weights)
        self.mean = data["mean"]
        self.std = data["std"]
        self.drop_below = data["drop_below"]

    @torch.inference_mode()
    def select(self, times, scores, positions, cues, quality, thresholds):
        times = np.asarray(times)
        originals = decode_events(scores, thresholds)
        eligible = [
            times[e["frame_number"]] - times[0] >= CONTEXT_RADIUS
            and times[-1] - times[e["frame_number"]] >= CONTEXT_RADIUS
            for e in originals
        ]
        if not any(eligible):
            return originals
        # Weak local peaks delimit the feature window of their stronger neighbors.
        peaks = decode_events(scores, {kind: value / 2 for kind, value in thresholds.items()})
        features = candidate_features(times, scores, positions, cues, quality, peaks, originals)
        key = lambda e: (e["frame_number"], e["event_type"])
        original_keys = {key(e) for e in originals}
        strong = torch.tensor([key(e) in original_keys for e in peaks], dtype=torch.float32)
        standardized = ((torch.from_numpy(features) - self.mean) / self.std).clamp(-6, 6)
        x = torch.column_stack((standardized, strong))
        balance = x.new_tensor([.4, .6])
        scores_by_member = [model(x).sigmoid() @ balance for model in self.members]
        probabilities = torch.stack(scores_by_member).mean(0).tolist()
        values = {key(e): score for e, score in zip(peaks, probabilities, strict=True)}
        return [
            e for e, valid in zip(originals, eligible, strict=True)
            if not valid or values[key(e)] > self.drop_below
        ]
