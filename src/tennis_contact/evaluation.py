"""把逐帧事件分数解码为击球与落地。"""

from __future__ import annotations

from typing import Any

import numpy as np


EVENT_TYPES = ("hit", "bounce")
PRIMARY_THRESHOLDS = {"hit": 0.60, "bounce": 0.48}


def _scores(value: np.ndarray) -> np.ndarray:
    if not isinstance(value, np.ndarray) or value.ndim != 2 or value.shape[1:] != (2,):
        raise ValueError("scores must be a numpy array with shape [N, 2]")
    if not np.isfinite(value).all():
        raise ValueError("scores must be finite")
    if np.any(value < 0) or np.any(value > 1):
        raise ValueError("scores must be probabilities in [0, 1]")
    return value


def _thresholds(value: dict[str, float]) -> dict[str, float]:
    if set(value) != set(EVENT_TYPES):
        raise ValueError("thresholds must contain exactly hit and bounce")
    result = {event_type: float(value[event_type]) for event_type in EVENT_TYPES}
    if not all(np.isfinite(threshold) and 0 <= threshold <= 1.01 for threshold in result.values()):
        raise ValueError("thresholds must be finite and between 0 and 1.01")
    return result


def _peak_indices(values: np.ndarray) -> list[int]:
    if not len(values):
        return []
    starts = np.concatenate(([0], np.flatnonzero(values[1:] != values[:-1]) + 1))
    grouped = values[starts]
    peaks = grouped > 0
    peaks[1:] &= grouped[1:] > grouped[:-1]
    peaks[:-1] &= grouped[:-1] > grouped[1:]
    return starts[peaks].tolist()


def decode_events(
    scores: np.ndarray,
    thresholds: dict[str, float],
    nms_radius: int = 5,
) -> list[dict[str, Any]]:
    """将单视频原生帧轴上的密集hit/bounce分数解码为事件。"""
    values = _scores(scores)
    limits = _thresholds(thresholds)
    if isinstance(nms_radius, bool) or not isinstance(nms_radius, int) or nms_radius < 0:
        raise ValueError("nms_radius must be a non-negative integer")

    events: list[dict[str, Any]] = []
    for column, event_type in enumerate(EVENT_TYPES):
        candidates = [
            (frame_number, float(values[frame_number, column]))
            for frame_number in _peak_indices(values[:, column])
            if values[frame_number, column] >= limits[event_type]
        ]
        occupied = np.zeros(len(values), dtype=bool)
        for frame_number, score in sorted(candidates, key=lambda item: (-item[1], item[0])):
            if occupied[frame_number]:
                continue
            occupied[max(0, frame_number - nms_radius) : frame_number + nms_radius + 1] = True
            events.append({"frame_number": frame_number, "event_type": event_type, "score": score})
    return sorted(events, key=lambda event: (event["frame_number"], event["event_type"]))
