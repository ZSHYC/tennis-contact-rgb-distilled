from __future__ import annotations

from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
import json
import math
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch


FRAME_SIZE = (448, 796)


def _video_path(path: Path) -> Path:
    if path.suffix.lower() not in {".mp4", ".mov"}:
        raise ValueError(f"unsupported video extension: {path.suffix}")
    if "visualization" in {part.lower() for part in path.parts} or "_visualized" in path.stem.lower():
        raise ValueError(f"visualized video is not model input: {path}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def probe_video(video: Path) -> np.ndarray:
    video = _video_path(Path(video).resolve())
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_packets",
        "-show_entries", "packet=pts,flags:stream=time_base", "-of", "json", str(video),
    ]
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True)
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        detail = getattr(exc, "stderr", "")
        raise ValueError(f"ffprobe failed for {video}: {detail}") from exc
    try:
        payload = json.loads(result.stdout)
        streams = payload["streams"]
        if len(streams) != 1:
            raise ValueError
        time_base = float(Fraction(streams[0]["time_base"]))
        # B frames arrive in decode order; edit-list preroll is decoded but not displayed.
        timestamps = sorted(int(row["pts"]) for row in payload["packets"] if "D" not in row["flags"])
        values = [timestamp * time_base for timestamp in timestamps]
    except (KeyError, TypeError, ValueError, ZeroDivisionError, json.JSONDecodeError) as exc:
        raise ValueError(f"ffprobe returned invalid frame PTS: {video}") from exc
    times = np.asarray(values, dtype=np.float64)
    if not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError(f"video PTS must be finite and strictly increasing: {video}")
    return times


class FrameReader:
    """读取并有界复用已完成模型像素处理的帧。"""

    _MAX_SEQUENTIAL_GAP = 156

    def __init__(
        self,
        max_cached_frames: int = 256,
        *,
        pin_memory: bool = False,
        frame_size: tuple[int, int] | None = None,
        jpeg_roundtrip: bool = True,
        frame_times: dict[Path, np.ndarray] | None = None,
    ) -> None:
        if isinstance(max_cached_frames, bool) or not isinstance(max_cached_frames, int) or max_cached_frames < 1:
            raise ValueError("max_cached_frames must be a positive integer")
        self.max_cached_frames = max_cached_frames
        self.pin_memory = pin_memory
        self.frame_size = FRAME_SIZE if frame_size is None else frame_size
        self.jpeg_roundtrip = jpeg_roundtrip
        self._frame_times = frame_times or {}
        self._frames: OrderedDict[tuple[Path, int], torch.Tensor] = OrderedDict()
        self._regular_timeline: dict[Path, bool] = {}
        self._capture = None
        self._video: Path | None = None
        self._next_index = 0
        self._executor: ThreadPoolExecutor | None = None

    def __enter__(self) -> FrameReader:
        return self

    def __exit__(self, *_exc_info) -> None:
        self.close()

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
        self._capture = None
        self._video = None
        self._next_index = 0
        self._executor = None
        self._frames.clear()
        self._regular_timeline.clear()

    def _open(self, video: Path) -> bool:
        import cv2

        if self._video == video and self._capture is not None:
            return False
        if self._capture is not None:
            self._capture.release()
        capture = cv2.VideoCapture(str(video))
        if not capture.isOpened():
            capture.release()
            raise ValueError(f"cannot open video: {video}")
        self._capture, self._video, self._next_index = capture, video, 0
        return True

    def _seek_time(self, video: Path, index: int, timestamp: float) -> np.ndarray:
        import cv2

        capture = self._capture
        preroll, tolerance = 2.0, 2e-6
        while capture.set(cv2.CAP_PROP_POS_MSEC, max(0.0, timestamp - preroll) * 1000) and capture.grab():
            actual = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            # OpenCV may land after the target when seeking in a variable-rate video.
            if actual > timestamp + tolerance and preroll < timestamp:
                preroll *= 2
                continue
            while actual < timestamp - tolerance and capture.grab():
                actual = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if abs(actual - timestamp) <= tolerance:
                ok, frame = capture.retrieve()
                if ok:
                    return frame
            break
        raise ValueError(f"cannot seek to frame {index} at {timestamp:.6f}s: {video}")

    def _decode(self, video: Path, index: int) -> np.ndarray:
        import cv2

        opened = self._open(video)
        if index < self._next_index or (
            index > self._next_index
            and (opened or index - self._next_index > self._MAX_SEQUENTIAL_GAP)
        ):
            times = self._frame_times.get(video)
            if video not in self._regular_timeline:
                intervals = np.diff(probe_video(video) if times is None else times)
                self._regular_timeline[video] = len(intervals) < 2 or bool(
                    np.allclose(intervals, intervals[0], rtol=0, atol=1e-4)
                )
            if self._regular_timeline[video]:
                self._capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                self._next_index = index
            elif (
                times is not None
                and index > self._next_index
                and times[index] - times[self._next_index] > 10
            ):
                frame = self._seek_time(video, index, float(times[index] - times[0]))
                self._next_index = index + 1
                return frame
            elif index < self._next_index:
                self._capture.release()
                self._capture = None
                self._open(video)
        while self._next_index < index:
            if not self._capture.grab():
                raise ValueError(f"cannot advance to frame {self._next_index}: {video}")
            self._next_index += 1
        ok, frame = self._capture.read()
        if not ok:
            raise ValueError(f"cannot decode frame {index}: {video}")
        self._next_index = index + 1
        return frame

    def _process_frame(self, frame: np.ndarray, video: Path, index: int) -> torch.Tensor:
        import cv2

        height, width = self.frame_size
        if frame.shape[:2] != self.frame_size:
            frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        if self.jpeg_roundtrip:
            encoded, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            frame = cv2.imdecode(jpeg, cv2.IMREAD_COLOR) if encoded else None
            if frame is None:
                raise ValueError(f"JPEG95 roundtrip failed for frame {index}: {video}")
        return torch.from_numpy(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)

    def read(self, video: Path, frame_indices: np.ndarray) -> torch.Tensor:
        video = _video_path(Path(video).resolve())
        indices = np.asarray(frame_indices)
        if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer) or np.any(indices < 0):
            raise ValueError("frame_indices must be a one-dimensional non-negative integer array")
        if not len(indices):
            return torch.empty((0, 3, *self.frame_size), dtype=torch.uint8)

        requested = list(map(int, np.unique(indices)))
        decoded: dict[int, torch.Tensor] = {}
        for index in requested:
            key = (video, index)
            frame = self._frames.get(key)
            if frame is not None:
                self._frames.move_to_end(key)
                decoded[index] = frame
        missing = [index for index in requested if index not in decoded]
        if missing:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="rgb-pixels")
            pending = deque()

            def resolve() -> None:
                index, future = pending.popleft()
                frame = future.result()
                self._frames[(video, index)] = decoded[index] = frame
                if len(self._frames) > self.max_cached_frames:
                    self._frames.popitem(last=False)

            try:
                for index in missing:
                    pending.append((
                        index,
                        self._executor.submit(self._process_frame, self._decode(video, index), video, index),
                    ))
                    if len(pending) == 4:
                        resolve()
                while pending:
                    resolve()
            except BaseException:
                for _index, future in pending:
                    future.cancel()
                raise
        # TCHW API with CTHW storage makes the model's NCTHW view contiguous.
        window = torch.empty(
            (3, len(indices), *self.frame_size), dtype=torch.uint8, pin_memory=self.pin_memory
        ).permute(1, 0, 2, 3)
        return torch.stack([decoded[int(index)] for index in indices], out=window)


def read_frames(video: Path, frame_indices: np.ndarray) -> torch.Tensor:
    with FrameReader() as reader:
        return reader.read(video, frame_indices)


def _nearest(frame_times: np.ndarray, targets: np.ndarray) -> np.ndarray:
    right = np.searchsorted(frame_times, targets).clip(max=len(frame_times) - 1)
    left = (right - 1).clip(min=0)
    choose_right = np.abs(frame_times[right] - targets) < np.abs(frame_times[left] - targets)
    return np.where(choose_right, right, left)


def _logical_targets(frame_times: np.ndarray, logical: np.ndarray, rate: float) -> tuple[np.ndarray, np.ndarray]:
    offsets = logical / rate
    targets = frame_times[0] + offsets
    tolerance = np.finfo(np.float64).eps * max(
        1.0, float(np.abs(frame_times).max()), float(np.abs(offsets).max(initial=0.0))
    ) * 4.0
    valid = (targets >= frame_times[0] - tolerance) & (targets <= frame_times[-1] + tolerance)
    return targets, valid


class WindowSampler:
    """一次构造视频的30Hz到原生帧映射，再切出各窗口。"""

    def __init__(self, frame_times: np.ndarray, rate: float = 30.0) -> None:
        times = np.asarray(frame_times, dtype=np.float64)
        if times.ndim != 1 or not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            raise ValueError("frame_times must be finite, one-dimensional, and strictly increasing")
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError("rate must be finite and positive")
        self.count = math.ceil(float(times[-1] - times[0]) * rate - 1e-8) + 1
        self._logical = np.arange(self.count, dtype=np.int64)
        self._targets, valid = _logical_targets(times, self._logical, rate)
        self._logical, self._targets = self._logical[valid], self._targets[valid]
        self.valid_count = len(self._logical)
        self._indices = _nearest(times, self._targets).astype(np.int64, copy=False)
        self._repeated = np.bincount(self._indices, minlength=len(times))

    def window_start(self, time: float, core_steps: int = 100) -> int:
        """Choose the core containing the logical sample closest to this PTS."""
        index = int(_nearest(self._targets, np.array([time]))[0])
        return int(self._logical[index]) // core_steps * core_steps

    def window(self, start: int, core_steps: int = 100, halo: int = 28) -> dict[str, np.ndarray]:
        if not isinstance(start, (int, np.integer)) or start < 0 or core_steps < 1 or halo < 0:
            raise ValueError("start/halo must be non-negative integers and core_steps must be positive")
        if start >= self.count:
            raise ValueError("window start is outside the logical video axis")
        stop = min(self.count, start + core_steps)
        first = np.searchsorted(self._logical, start - halo, side="left")
        last = np.searchsorted(self._logical, stop + halo, side="left")
        logical = self._logical[first:last]
        targets = self._targets[first:last]
        indices = self._indices[first:last]
        core_mask = (logical >= start) & (logical < stop)
        weights = core_mask.astype(np.float32) / np.maximum(self._repeated[indices], 1)
        return {
            "indices": indices,
            "logical_indices": logical,
            "times": targets,
            "core_mask": core_mask,
            "core_indices": np.flatnonzero(core_mask),
            "weights": weights,
        }


def sample_window(
    frame_times: np.ndarray, start: int, core_steps: int = 100, halo: int = 28, rate: float = 30.0
) -> dict[str, np.ndarray]:
    return WindowSampler(frame_times, rate).window(start, core_steps, halo)
