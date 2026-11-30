"""Read normalized ball coordinates and visibility from the motion head."""

from __future__ import annotations

import torch


def ball_position_readout(
    output: dict[str, torch.Tensor], grid_size: tuple[int, int]
) -> torch.Tensor:
    """Return normalized x, y and visibility from the 3x3 area around each peak."""
    spatial = output["spatial_logits"]
    height, width = grid_size
    if spatial.ndim != 2 or spatial.shape[1] != height * width:
        raise ValueError("spatial logits do not match grid_size")
    peak = spatial.argmax(dim=1)
    peak_y, peak_x = peak.div(width, rounding_mode="floor"), peak.remainder(width)
    offsets = peak.new_tensor([
        [-1, -1], [0, -1], [1, -1],
        [-1, 0], [0, 0], [1, 0],
        [-1, 1], [0, 1], [1, 1],
    ])
    x = peak_x[:, None] + offsets[:, 0]
    y = peak_y[:, None] + offsets[:, 1]
    valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    cells = y.clamp(0, height - 1) * width + x.clamp(0, width - 1)
    local_logits = spatial.gather(1, cells).masked_fill(~valid, -torch.inf)
    weights = local_logits.softmax(dim=1)
    normalized_x = ((x + 0.5) / width * weights).masked_fill(~valid, 0).sum(dim=1)
    normalized_y = ((y + 0.5) / height * weights).masked_fill(~valid, 0).sum(dim=1)
    visibility = output["presence_logit"].sigmoid()
    return torch.stack((normalized_x, normalized_y, visibility), dim=1)
