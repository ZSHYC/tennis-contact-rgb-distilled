"""原视频逐窗推理，以及完整原生时间轴还原。"""

from contextlib import closing, nullcontext
from itertools import repeat

from time import perf_counter

import numpy as np
import torch


MOTION_BATCH = 64


class _LogitAccumulator:
    def __init__(self, frame_times):
        self.times = np.asarray(frame_times, dtype=np.float64)
        self.sums = torch.zeros(len(self.times), 3, dtype=torch.float32)
        self.counts = np.zeros(len(self.times), dtype=np.int64)

    def add(self, window, values):
        frames = window["indices"][window["core_mask"]]
        self.sums.index_add_(0, torch.from_numpy(frames), values[window["core_mask"]].float())
        np.add.at(self.counts, frames, 1)

    def finish(self):
        unique = np.flatnonzero(self.counts)
        averaged = self.sums[unique] / torch.from_numpy(self.counts[unique])[:, None]
        return np.stack([
            np.interp(self.times, self.times[unique], column.numpy())
            for column in averaged.T
        ], axis=1).astype(np.float32)


def _packed_logits(output):
    return torch.cat((
        output["eventness_logit"][:, None], output["type_logits"],
    ), dim=1).detach().cpu()


def restore_logits(windows, outputs, frame_times):
    """重复 native 槽先平均 logits，再按真实 PTS 插值；halo 不参与输出。"""
    accumulator = _LogitAccumulator(frame_times)
    for window, output in zip(windows, outputs, strict=True):
        accumulator.add(window, _packed_logits(output))
    return accumulator.finish()


def _event_result(video, frame_times, thresholds, logits, select_events=None):
    from .evaluation import decode_events

    packed = torch.from_numpy(logits)
    scores = (packed[:, :1].sigmoid() * packed[:, 1:].softmax(-1)).numpy()
    events = decode_events(scores, thresholds) if select_events is None else select_events(scores)
    for event in events:
        event["time_seconds"] = float(
            frame_times[event["frame_number"]] - frame_times[0]
        )
    return {
        "model": "TennisContactNet",
        "video": str(video),
        "frame_times": np.asarray(frame_times).tolist(),
        "scores": scores.tolist(),
        "events": events,
        "thresholds": thresholds,
    }


def _predict_with_motion_ball(
    model,
    video,
    frame_times,
    *,
    target,
    thresholds,
    frame_size,
    precision,
    started,
    ball_positions,
):
    from .motion_ball import GRID, motion_inputs
    from .motion_quality import motion_detection_confidence, motion_quality_cues
    from .observations import ball_position_readout
    from .pipeline import prefetch
    from .shared_rgb import shared_rgb_windows

    accumulator = _LogitAccumulator(frame_times)
    positions = np.empty((len(frame_times), 3), dtype=np.float32)
    calibration = model.motion_ball_quality
    cues = np.empty((len(frame_times), 4), dtype=np.float32)
    reading = event_forward = motion_forward = restoring = 0.0
    slots = windows = native_frames = 0
    source = shared_rgb_windows(
        video,
        frame_times,
        event_frame_size=frame_size,
        jpeg_roundtrip=getattr(model, "jpeg_roundtrip", True),
        pin_memory=target.type == "cuda",
    )

    def read_next(_):
        tick = perf_counter()
        return next(source, None), perf_counter() - tick

    motion_bf16 = target.type == "cuda" and precision == "fp16"
    with (
        torch.inference_mode(),
        closing(source),
        prefetch(repeat(None), read_next) as prepared,
    ):
        for batch, read_elapsed in prepared:
            reading += read_elapsed
            if batch is None:
                break
            window, rgb, native, motion_rgb, triplets, scales = batch
            if window["core_mask"].any():
                tick = perf_counter()
                rgb = rgb.to(target, non_blocking=True)
                output = model(rgb, precision=precision)
                values = _packed_logits(output)
                if not bool(values.isfinite().all()):
                    raise FloatingPointError("模型输出包含非有限值")
                event_forward += perf_counter() - tick
                slots += len(rgb)
                windows += 1
                tick = perf_counter()
                accumulator.add(window, values)
                restoring += perf_counter() - tick
                del output, rgb
            if not len(native):
                continue
            tick = perf_counter()
            motion_rgb = motion_rgb.to(target, non_blocking=True)
            triplets, scales = triplets.to(target), scales.to(target)
            chunks = []
            for first in range(0, len(native), MOTION_BATCH):
                section = slice(first, first + MOTION_BATCH)
                inputs = motion_inputs(motion_rgb, triplets[section], scales[section])
                with (
                    torch.autocast("cuda", dtype=torch.bfloat16)
                    if motion_bf16
                    else nullcontext()
                ):
                    output = model.motion_ball_head(inputs)
                current = ball_position_readout(output, GRID)
                if not bool(current.isfinite().all()):
                    raise FloatingPointError("运动球头输出包含非有限值")
                values = torch.cat((current, motion_quality_cues(output, GRID)), dim=1)
                chunks.append(values.cpu())
                del inputs, output
            motion_values = torch.cat(chunks).numpy()
            positions[native] = motion_values[:, :3]
            cues[native] = motion_values[:, 3:]
            native_frames += len(native)
            motion_forward += perf_counter() - tick
            del motion_rgb, triplets, scales

    if native_frames != len(frame_times) or not np.isfinite(positions).all():
        raise RuntimeError("motion-ball output does not cover the native timeline")
    tick = perf_counter()
    select_events = None
    event_calibration = getattr(model, "event_calibration", None)
    if event_calibration is not None:
        def select_events(scores):
            return event_calibration.select(
                frame_times, scores, positions, cues, calibration, thresholds,
            )
    result = _event_result(video, frame_times, thresholds, accumulator.finish(), select_events)
    restoring += perf_counter() - tick
    if ball_positions:
        result["ball_positions"] = positions.tolist()
        result["ball_detection_confidence"] = motion_detection_confidence(
            positions, cues, frame_times, calibration
        ).tolist()
        result["ball_detection_threshold"] = calibration["threshold"]
    wall = perf_counter() - started
    result["cost"] = {
        "wall_seconds": wall,
        "read_seconds": reading,
        "forward_seconds": event_forward,
        "motion_forward_seconds": motion_forward,
        "restore_and_decode_seconds": restoring,
        "native_frames": len(frame_times),
        "native_motion_frames": native_frames,
        "windows": windows,
        "logical_rgb_slots": slots,
        "native_frames_per_second": len(frame_times) / wall,
        "peak_allocated_bytes": (
            torch.cuda.max_memory_allocated(target) if target.type == "cuda" else 0
        ),
    }
    return result


def predict_video(
    model, video, frame_times, *, device="cpu", thresholds=None, frame_size=None, precision=None,
    ball_positions=False,
):
    """推理完整视频。显式 FP32 使用未融合的模型，便于与历史 FP32 结果对照。"""
    from .data import FrameReader, WindowSampler
    from .pipeline import prefetch

    started = perf_counter()
    target = torch.device(device)
    model.eval()
    if precision != "fp32":
        model.fuse_for_inference()
    model.to(target)
    precision = precision or ("fp16" if target.type == "cuda" else "fp32")
    thresholds = thresholds or {"hit": .60, "bounce": .48}
    if target.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats(target)

    if ball_positions or getattr(model, "event_calibration", None) is not None:
        from .data import FRAME_SIZE

        return _predict_with_motion_ball(
            model,
            video,
            frame_times,
            target=target,
            thresholds=thresholds,
            frame_size=FRAME_SIZE if frame_size is None else tuple(frame_size),
            precision=precision,
            started=started,
            ball_positions=ball_positions,
        )

    sampler = WindowSampler(frame_times)
    accumulator = _LogitAccumulator(frame_times)
    reading, forward, restoring, slots, windows = 0., 0., 0., 0, 0

    with FrameReader(
        max_cached_frames=56, pin_memory=target.type == "cuda", frame_size=frame_size,
        jpeg_roundtrip=getattr(model, "jpeg_roundtrip", True),
    ) as reader, torch.inference_mode():
        def load(start):
            tick = perf_counter()
            window = sampler.window(start)
            if not window["core_mask"].any():
                return window, None, perf_counter() - tick
            rgb = reader.read(video, window["indices"])
            return window, rgb, perf_counter() - tick

        with prefetch(range(0, sampler.count, 100), load) as prepared:
            for window, rgb, elapsed in prepared:
                reading += elapsed
                if not window["core_mask"].any():
                    continue
                tick = perf_counter()
                rgb = rgb.to(target, non_blocking=True)
                output = model(rgb, precision=precision)
                values = _packed_logits(output)
                if not bool(values.isfinite().all()):
                    raise FloatingPointError("模型输出包含非有限值")
                forward += perf_counter() - tick
                slots += len(rgb)
                windows += 1
                tick = perf_counter()
                accumulator.add(window, values)
                restoring += perf_counter() - tick
                del output, rgb

    tick = perf_counter()
    result = _event_result(video, frame_times, thresholds, accumulator.finish())
    restoring += perf_counter() - tick
    wall = perf_counter() - started
    result["cost"] = {
        "wall_seconds": wall,
        "read_seconds": reading,
        "forward_seconds": forward,
        "restore_and_decode_seconds": restoring,
        "native_frames": len(frame_times),
        "windows": windows,
        "logical_rgb_slots": slots,
        "native_frames_per_second": len(frame_times) / wall,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(target) if target.type == "cuda" else 0,
    }
    return result
