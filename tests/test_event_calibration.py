import numpy as np
import torch

from tennis_contact.event_calibration import EventCalibration, readout


def test_event_review_preserves_peaks_without_complete_temporal_context():
    network = readout()
    for p in network.parameters():
        torch.nn.init.zeros_(p)
    network[-1].bias.data.fill_(-10)
    review = EventCalibration({
        "mean": torch.zeros(34), "std": torch.ones(34),
        "members": [network.state_dict()], "drop_below": .29,
    })
    times = np.arange(120) / 30
    scores = np.full((120, 2), .01, dtype=np.float32)
    scores[[2, 46, 118], 0] = .85
    scores[72, 1] = .33
    positions = np.full((120, 3), .5)
    cues = np.full((120, 4), .5)
    quality = {"weights": [0.] * 7, "mean": [0.] * 6, "scale": [1.] * 6}
    events = review.select(times, scores, positions, cues, quality, {"hit": .6, "bounce": .48})
    assert [e["frame_number"] for e in events] == [2, 118]
    assert all(e["event_type"] == "hit" for e in events)
