import copy
from pathlib import Path

import pytest
import torch

from tennis_contact._x3d import _FrameSE
from tennis_contact.model import TennisContactNet, load_model
from tennis_contact.motion_ball import MotionBallHead


ROOT = Path(__file__).resolve().parents[1]


def test_release_checkpoint_includes_event_ball_and_calibration_weights():
    model, metadata = load_model(ROOT / "weights/tracknetv5-distilled.pt")
    assert isinstance(model.motion_ball_head, MotionBallHead)
    assert sum(p.numel() for p in model.motion_ball_head.parameters()) == 23_705
    assert sum(p.numel() for p in model.parameters()) == 6_821_295
    assert metadata["frame_size"] == [720, 1280]
    assert metadata["thresholds"] == {"hit": .60, "bounce": .48}
    assert model.motion_ball_quality["threshold"] == .1592513236841387
    review = model.event_calibration
    assert review.drop_below == .28777191042900085
    assert len(review.members) == 2
    assert sum(p.numel() for member in review.members for p in member.parameters()) == 5_908
    rgb = torch.zeros(2, 3, 32, 32, dtype=torch.uint8)
    with torch.inference_mode():
        result = model(rgb)
    assert result["eventness_logit"].shape == (2,)
    assert result["type_logits"].shape == (2, 2)
    assert result["state"].shape == (2, 68)


def test_inference_fusion_is_complete_close_and_idempotent():
    torch.manual_seed(11)
    model = TennisContactNet().eval()
    assert sum(isinstance(module, torch.nn.BatchNorm3d) for module in model.modules()) == 83
    fused = copy.deepcopy(model)
    rgb = torch.randint(0, 256, (2, 3, 32, 32), dtype=torch.uint8)
    with torch.inference_mode():
        expected = model(rgb)
        returned = fused.fuse_for_inference()
        actual = fused(rgb)
    assert returned is fused
    assert not any(isinstance(module, torch.nn.BatchNorm3d) for module in fused.modules())
    assert sum(isinstance(module, _FrameSE) for module in fused.modules()) == 15
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key], rtol=1e-5, atol=1e-6)
    state = {key: value.clone() for key, value in fused.state_dict().items()}
    assert fused.fuse_for_inference() is fused
    assert all(torch.equal(state[key], value) for key, value in fused.state_dict().items())

    with pytest.raises(ValueError, match="eval"):
        TennisContactNet().fuse_for_inference()


def test_input_and_precision_validation():
    model = TennisContactNet()
    with pytest.raises(ValueError, match="uint8"):
        model(torch.zeros(2, 3, 32, 32))
    with pytest.raises(ValueError, match="precision"):
        model(torch.zeros(2, 3, 32, 32, dtype=torch.uint8), precision="int8")


@pytest.mark.parametrize("precision,visual_dtype", [("bf16", torch.bfloat16), ("fp16", torch.float16)])
def test_reduced_precision_is_limited_to_visual_backbone(precision, visual_dtype):
    model = TennisContactNet().eval()
    observed = {}
    conv = next(module for module in model.modules() if isinstance(module, torch.nn.Conv3d))
    hooks = [
        conv.register_forward_hook(lambda _module, _args, value: observed.__setitem__("visual", value.dtype)),
        model.gru.register_forward_pre_hook(
            lambda _module, args: observed.__setitem__("temporal", args[0].dtype)
        ),
    ]
    with torch.inference_mode():
        output = model(torch.zeros(2, 3, 32, 32, dtype=torch.uint8), precision=precision)
    for hook in hooks:
        hook.remove()

    assert observed == {"visual": visual_dtype, "temporal": torch.float32}
    assert all(value.dtype == torch.float32 for value in output.values())
