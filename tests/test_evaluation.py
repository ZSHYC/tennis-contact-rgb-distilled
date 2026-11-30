import numpy as np

from tennis_contact.evaluation import PRIMARY_THRESHOLDS, decode_events


def test_decode_uses_left_edge_of_wide_plateau_and_primary_thresholds():
    scores = np.zeros((9, 2), dtype=np.float64)
    scores[2:6, 0] = 0.8
    scores[7, 1] = 0.5

    assert PRIMARY_THRESHOLDS == {"hit": 0.60, "bounce": 0.48}
    assert decode_events(scores, PRIMARY_THRESHOLDS) == [
        {"frame_number": 2, "event_type": "hit", "score": 0.8},
        {"frame_number": 7, "event_type": "bounce", "score": 0.5},
    ]


def test_decode_nms_breaks_equal_score_ties_by_earlier_frame():
    scores = np.zeros((10, 2), dtype=np.float64)
    scores[[2, 6], 0] = 0.9

    assert decode_events(scores, {"hit": 0.5, "bounce": 0.5}) == [
        {"frame_number": 2, "event_type": "hit", "score": 0.9}
    ]
