"""Fixed confidence cues and calibrated reliability for motion ball detections."""

from __future__ import annotations

import numpy as np
import torch


_PIXELS = np.asarray((1280.0, 720.0))


def motion_quality_cues(
    output: dict[str, torch.Tensor], grid: tuple[int, int]
) -> torch.Tensor:
    """Return presence, peak, outside-3x3 margin, and local probability mass."""
    spatial = output["spatial_logits"].float()
    height, width = grid
    if spatial.ndim != 2 or spatial.shape[1] != height * width:
        raise ValueError("spatial logits do not match grid")
    peak, peak_cell = spatial.max(dim=1)
    peak_y = peak_cell.div(width, rounding_mode="floor")
    peak_x = peak_cell.remainder(width)
    y = torch.arange(height, device=spatial.device)[None, :, None]
    x = torch.arange(width, device=spatial.device)[None, None, :]
    local = ((y - peak_y[:, None, None]).abs() <= 1) & (
        (x - peak_x[:, None, None]).abs() <= 1
    )
    spatial_grid = spatial.reshape(-1, height, width)
    outside_peak = spatial_grid.masked_fill(local, -torch.inf).flatten(1).max(1).values
    outside_peak = torch.where(torch.isfinite(outside_peak), outside_peak, peak)
    local_mass = (spatial.softmax(1).reshape_as(spatial_grid) * local).sum((1, 2))
    return torch.column_stack((
        output["presence_logit"].float().sigmoid(),
        peak,
        peak - outside_peak,
        local_mass,
    ))


def motion_detection_confidence(
    positions, cues, frame_times, calibration
) -> np.ndarray:
    """Apply the fixed six-cue V155 logistic reliability calibration."""
    positions = np.asarray(positions, dtype=np.float64)
    cues = np.asarray(cues, dtype=np.float64)
    times = np.asarray(frame_times, dtype=np.float64)
    if (
        positions.ndim != 2
        or positions.shape[1] < 2
        or cues.shape != (len(positions), 4)
        or times.shape != (len(positions),)
    ):
        raise ValueError("positions, cues, and frame_times must align as [N,*], [N,4], [N]")
    if np.any(np.diff(times) <= 0):
        raise ValueError("frame_times must be strictly increasing")

    count = len(positions)
    points = positions[:, :2] * _PIXELS
    left = np.full(count, np.inf)
    right = np.full(count, np.inf)
    two_sided = np.zeros(count)
    if count >= 3:
        left_velocity = (points[1:-1] - points[:-2]) / np.diff(times[:-1])[:, None]
        left[2:] = np.linalg.norm(
            points[2:] - points[1:-1]
            - left_velocity * np.diff(times[1:])[:, None],
            axis=1,
        )
        right_velocity = (points[2:] - points[1:-1]) / np.diff(times[1:])[:, None]
        right[:-2] = np.linalg.norm(
            points[:-2] - points[1:-1]
            + right_velocity * np.diff(times[:-1])[:, None],
            axis=1,
        )
        fraction = np.diff(times[:-1]) / (times[2:] - times[:-2])
        interpolated = points[:-2] + (points[2:] - points[:-2]) * fraction[:, None]
        two_sided[1:-1] = -np.log1p(
            np.linalg.norm(points[1:-1] - interpolated, axis=1)
        )
    one_sided_error = np.minimum(left, right)
    one_sided = np.zeros(count)
    available = np.isfinite(one_sided_error)
    one_sided[available] = -np.log1p(one_sided_error[available])

    probability = np.clip(cues[:, (0, 3)], 1e-5, 1 - 1e-5)
    features = np.column_stack((
        np.log(probability[:, 0] / (1 - probability[:, 0])),
        cues[:, 1],
        cues[:, 2],
        np.log(probability[:, 1] / (1 - probability[:, 1])),
        one_sided,
        two_sided,
    ))
    mean = np.asarray(calibration["mean"], dtype=np.float64)
    scale = np.asarray(calibration["scale"], dtype=np.float64)
    weights = np.asarray(calibration["weights"], dtype=np.float64)
    if mean.shape != (6,) or scale.shape != (6,) or weights.shape != (7,):
        raise ValueError("calibration needs mean[6], scale[6], and weights[7]")
    if np.any(scale <= 0):
        raise ValueError("calibration scale must be positive")
    score = weights[0] + ((features - mean) / scale) @ weights[1:]
    confidence = np.empty_like(score)
    positive = score >= 0
    confidence[positive] = 1 / (1 + np.exp(-score[positive]))
    exponential = np.exp(score[~positive])
    confidence[~positive] = exponential / (1 + exponential)
    return confidence


__all__ = ["motion_detection_confidence", "motion_quality_cues"]
