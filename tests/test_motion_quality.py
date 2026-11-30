import numpy as np
import torch

from tennis_contact.motion_quality import motion_detection_confidence, motion_quality_cues


def test_motion_quality_cues_match_direct_clipped_neighborhood_formula():
    spatial = torch.zeros(2, 20)
    spatial[0, 0], spatial[0, 1], spatial[0, 19] = 10, 9, 7
    spatial[1, 19], spatial[1, 18], spatial[1, 0] = 6, 5.5, 5
    output = {
        "spatial_logits": spatial,
        "presence_logit": torch.tensor([2.0, -2.0]),
    }

    cues = motion_quality_cues(output, (4, 5))

    probability = spatial.softmax(1).reshape(2, 4, 5)
    expected = torch.tensor([
        [torch.sigmoid(torch.tensor(2.0)), 10, 3, probability[0, :2, :2].sum()],
        [torch.sigmoid(torch.tensor(-2.0)), 6, 1, probability[1, -2:, -2:].sum()],
    ])
    torch.testing.assert_close(cues, expected)
    assert torch.isfinite(cues).all()

    single = motion_quality_cues({
        "spatial_logits": torch.tensor([[4.0]]),
        "presence_logit": torch.tensor([20.0]),
    }, (1, 1))
    torch.testing.assert_close(single, torch.tensor([[1.0, 4.0, 0.0, 1.0]]))
    assert torch.isfinite(single).all()


def _direct_features(positions, cues, times):
    points = positions[:, :2] * np.array([1280, 720])
    result = []
    for index in range(len(points)):
        residuals = []
        if index >= 2:
            velocity = (points[index - 1] - points[index - 2]) / (
                times[index - 1] - times[index - 2]
            )
            residuals.append(np.linalg.norm(
                points[index] - points[index - 1]
                - velocity * (times[index] - times[index - 1])
            ))
        if index + 2 < len(points):
            velocity = (points[index + 2] - points[index + 1]) / (
                times[index + 2] - times[index + 1]
            )
            residuals.append(np.linalg.norm(
                points[index] - points[index + 1]
                + velocity * (times[index + 1] - times[index])
            ))
        one_sided = -np.log1p(min(residuals)) if residuals else 0.0
        if 0 < index < len(points) - 1:
            line = points[index - 1] + (points[index + 1] - points[index - 1]) * (
                (times[index] - times[index - 1])
                / (times[index + 1] - times[index - 1])
            )
            two_sided = -np.log1p(np.linalg.norm(points[index] - line))
        else:
            two_sided = 0.0
        p = np.clip(cues[index, [0, 3]], 1e-5, 1 - 1e-5)
        result.append([
            np.log(p[0] / (1 - p[0])),
            cues[index, 1],
            cues[index, 2],
            np.log(p[1] / (1 - p[1])),
            one_sided,
            two_sided,
        ])
    return np.asarray(result)


def test_motion_detection_confidence_matches_v154_formula_and_is_stable():
    positions = np.array([
        [0.10, 0.20, 0.9],
        [0.12, 0.22, 0.9],
        [0.15, 0.25, 0.9],
        [0.19, 0.29, 0.9],
        [0.24, 0.34, 0.9],
    ])
    cues = np.array([
        [0.0, 2.0, 0.4, 1.0],
        [0.2, 2.1, 0.5, 0.8],
        [0.5, 2.2, 0.6, 0.6],
        [0.8, 2.3, 0.7, 0.2],
        [1.0, 2.4, 0.8, 0.0],
    ])
    times = np.array([0.0, 0.04, 0.10, 0.13, 0.20])
    calibration = {
        "mean": [0.2, 2.0, 0.5, -0.2, -1.0, -1.2],
        "scale": [1.1, 0.7, 0.8, 1.2, 2.0, 2.5],
        "weights": [0.3, 0.2, -0.1, 0.4, 0.3, 0.5, -0.2],
    }

    features = _direct_features(positions, cues, times)
    score = calibration["weights"][0] + (
        (features - calibration["mean"]) / calibration["scale"]
    ) @ np.asarray(calibration["weights"])[1:]
    expected = 1 / (1 + np.exp(-score))
    actual = motion_detection_confidence(positions, cues, times, calibration)

    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    assert np.isfinite(actual).all()

    single = motion_detection_confidence(
        positions[:1], cues[:1], times[:1], calibration
    )
    single_features = _direct_features(positions[:1], cues[:1], times[:1])
    single_score = calibration["weights"][0] + (
        (single_features - calibration["mean"]) / calibration["scale"]
    ) @ np.asarray(calibration["weights"])[1:]
    np.testing.assert_allclose(single, 1 / (1 + np.exp(-single_score)))
    assert np.isfinite(single).all()
