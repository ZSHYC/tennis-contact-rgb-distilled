"""Adjacent-native-frame RGB ball localization."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


FRAME_SIZE = (288, 512)
GRID = (72, 128)


def motion_inputs(
    rgb: torch.Tensor, triplets: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    """Build normalized current-frame and time-scaled adjacent differences."""
    past, center, future = (rgb[triplets].float() / 255).unbind(1)
    return torch.cat((
        (center - 0.45) / 0.225,
        (center - past) * (scales[:, 0, None, None, None] / 0.225),
        (future - center) * (scales[:, 1, None, None, None] / 0.225),
    ), dim=1).contiguous(memory_format=torch.channels_last)


def native_triplets(
    frame_ids: np.ndarray, frame_times: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return adjacent native indices and 30 Hz-equivalent time scales."""
    indices = np.clip(
        frame_ids[:, None] + np.arange(-1, 2), 0, len(frame_times) - 1
    )
    spacing = np.diff(frame_times[indices], axis=1)
    scales = np.divide(
        1 / 30, spacing, out=np.zeros_like(spacing), where=spacing > 0
    )
    return indices, scales.astype(np.float32)


class MotionBallHead(nn.Module):
    """Three-frame stride-4 ball locator and visibility head."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(9, 16, 5, stride=2, padding=2), nn.SiLU(),
            nn.Conv2d(16, 24, 5, stride=2, padding=2), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=2, dilation=2), nn.SiLU(),
        ).to(memory_format=torch.channels_last)
        self.locator = nn.Conv2d(24, 1, 1, bias=False)
        self.presence = nn.Linear(24, 1)

    def forward(self, frames: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.encoder(frames)
        spatial = self.locator(features).flatten(1).float()
        pooled = (
            features.flatten(2).float() * spatial.softmax(1)[:, None]
        ).sum(2)
        return {
            "spatial_logits": spatial,
            "presence_logit": self.presence(pooled).squeeze(1).float(),
        }


__all__ = [
    "FRAME_SIZE",
    "GRID",
    "MotionBallHead",
    "motion_inputs",
    "native_triplets",
]
