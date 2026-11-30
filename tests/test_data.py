import threading
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from tennis_contact import data
from tennis_contact.data import (
    FrameReader,
    WindowSampler,
    probe_video,
    read_frames,
    sample_window,
)


def _video(path: Path, count: int = 4) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (32, 24))
    assert writer.isOpened()
    for value in range(count):
        writer.write(np.full((24, 32, 3), (value * 50, 0, 255 - value * 50), np.uint8))
    writer.release()


class _FakeCapture:
    def __init__(self, _path):
        self.index = 0

    def isOpened(self):
        return True

    def set(self, _prop, value):
        self.index = int(value)
        return True

    def grab(self):
        self.index += 1
        return True

    def read(self):
        frame = np.full((4, 6, 3), self.index % 256, dtype=np.uint8)
        self.index += 1
        return True, frame

    def release(self):
        pass


def _reference_frames(path: Path, indices: np.ndarray) -> torch.Tensor:
    capture = cv2.VideoCapture(str(path))
    decoded = {}
    try:
        for index in np.unique(indices):
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = capture.read()
            assert ok
            frame = cv2.resize(frame, (796, 448), interpolation=cv2.INTER_AREA)
            encoded, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            assert encoded
            frame = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
            decoded[int(index)] = torch.from_numpy(frame[:, :, ::-1].copy()).permute(2, 0, 1)
    finally:
        capture.release()
    return torch.stack([decoded[int(index)] for index in indices])


def _reference_window(frame_times, start, core_steps, halo, rate):
    count = int(np.ceil((frame_times[-1] - frame_times[0]) * rate - 1e-8)) + 1
    stop = min(count, start + core_steps)
    logical = np.arange(start - halo, stop + halo, dtype=np.int64)
    offsets = logical / rate
    targets = frame_times[0] + offsets
    tolerance = np.finfo(np.float64).eps * max(
        1.0, float(np.abs(frame_times).max()), float(np.abs(offsets).max(initial=0.0))
    ) * 4.0
    valid = (targets >= frame_times[0] - tolerance) & (targets <= frame_times[-1] + tolerance)
    logical, targets = logical[valid], targets[valid]
    right = np.searchsorted(frame_times, targets).clip(max=len(frame_times) - 1)
    left = (right - 1).clip(min=0)
    indices = np.where(
        np.abs(frame_times[right] - targets) < np.abs(frame_times[left] - targets), right, left
    )
    full_logical = np.arange(count, dtype=np.int64)
    full_targets = frame_times[0] + full_logical / rate
    full_valid = (full_targets >= frame_times[0] - tolerance) & (full_targets <= frame_times[-1] + tolerance)
    full_right = np.searchsorted(frame_times, full_targets[full_valid]).clip(max=len(frame_times) - 1)
    full_left = (full_right - 1).clip(min=0)
    full_indices = np.where(
        np.abs(frame_times[full_right] - full_targets[full_valid])
        < np.abs(frame_times[full_left] - full_targets[full_valid]),
        full_right,
        full_left,
    )
    repeated = np.bincount(full_indices, minlength=len(frame_times))
    core_mask = (logical >= start) & (logical < stop)
    return {
        "indices": indices.astype(np.int64, copy=False),
        "logical_indices": logical,
        "times": targets,
        "core_mask": core_mask,
        "core_indices": np.flatnonzero(core_mask),
        "weights": core_mask.astype(np.float32) / np.maximum(repeated[indices], 1),
    }


def test_frame_reader_reuses_processed_frames_without_changing_pixels(tmp_path):
    video = tmp_path / "frames.mp4"
    _video(video, count=12)
    with FrameReader(max_cached_frames=5) as reader:
        first = reader.read(video, np.array([0, 1, 2, 3, 4, 2]))
        capture = reader._capture
        second = reader.read(video, np.array([3, 4, 5, 6, 3]))
        backward = reader.read(video, np.array([1, 7, 1]))
        assert reader._capture is capture
        assert len(reader._frames) <= 5
    assert reader._capture is None
    assert not reader._frames

    assert torch.equal(first, _reference_frames(video, np.array([0, 1, 2, 3, 4, 2])))
    assert torch.equal(second, _reference_frames(video, np.array([3, 4, 5, 6, 3])))
    assert torch.equal(backward, _reference_frames(video, np.array([1, 7, 1])))


def test_direct_rgb_does_not_reencode_a_decoded_frame(tmp_path, monkeypatch):
    video = tmp_path / "frames.mp4"
    video.touch()
    monkeypatch.setattr(cv2, "VideoCapture", _FakeCapture)

    def unexpected_encode(*_args, **_kwargs):
        pytest.fail("direct RGB must skip JPEG encoding")

    monkeypatch.setattr(cv2, "imencode", unexpected_encode)
    with FrameReader(frame_size=(4, 6), jpeg_roundtrip=False) as reader:
        rgb = reader.read(video, np.array([0, 1, 0]))
    assert tuple(rgb.shape) == (3, 3, 4, 6)
    assert torch.equal(rgb[0], rgb[2])


@pytest.mark.parametrize("fps", [20, 60])
def test_sequential_windows_decode_each_required_frame_once(tmp_path, monkeypatch, fps):
    video = tmp_path / "frames.mp4"
    video.touch()
    monkeypatch.setattr(cv2, "VideoCapture", _FakeCapture)
    decode = FrameReader._decode
    decoded = []

    def count_decode(self, path, index):
        decoded.append(index)
        return decode(self, path, index)

    monkeypatch.setattr(FrameReader, "_decode", count_decode)
    sampler = WindowSampler(np.arange(13 * fps) / fps)
    requested = []
    with FrameReader(max_cached_frames=56, frame_size=(4, 6)) as reader:
        for start in range(0, sampler.valid_count, 100):
            indices = sampler.window(start)["indices"]
            requested.extend(indices)
            reader.read(video, indices)
    assert decoded == np.unique(requested).tolist()


@pytest.mark.parametrize("pinned", [False, True])
def test_frame_reader_assembles_model_layout_without_an_extra_window_copy(tmp_path, pinned):
    if pinned and not torch.cuda.is_available():
        pytest.skip("pinned host allocation requires CUDA")
    video = tmp_path / "layout.mp4"
    _video(video, count=5)
    indices = np.array([3, 0, 3, 2])
    with FrameReader(pin_memory=pinned) as reader:
        rgb = reader.read(video, indices)
    assert torch.equal(rgb, _reference_frames(video, indices))
    assert rgb.permute(1, 0, 2, 3).is_contiguous()
    assert rgb.is_pinned() == pinned


def test_frame_reader_overlaps_pixel_processing_and_closes_workers(tmp_path, monkeypatch):
    video = tmp_path / "parallel.mp4"
    video.touch()
    monkeypatch.setattr(data, "FRAME_SIZE", (4, 6))
    monkeypatch.setattr(cv2, "VideoCapture", _FakeCapture)
    rendezvous = threading.Barrier(2, timeout=1)
    worker_names = set()

    def process(frame, _video, _index):
        worker_names.add(threading.current_thread().name)
        rendezvous.wait()
        return torch.from_numpy(frame).permute(2, 0, 1)

    monkeypatch.setattr(FrameReader, "_process_frame", staticmethod(process))
    reader = FrameReader()
    with reader:
        rgb = reader.read(video, np.array([0, 1]))
        assert rgb[:, 0, 0, 0].tolist() == [0, 1]
        assert len(worker_names) == 2
    assert reader._executor is None


def test_frame_reader_propagates_worker_errors_and_can_be_reused(tmp_path, monkeypatch):
    video = tmp_path / "error.mp4"
    video.touch()
    monkeypatch.setattr(data, "FRAME_SIZE", (4, 6))
    monkeypatch.setattr(data, "probe_video", lambda _video: np.arange(3) / 30)

    monkeypatch.setattr(cv2, "VideoCapture", _FakeCapture)

    def fail_on_one(frame, _video, _index):
        if int(frame[0, 0, 0]) == 1:
            raise RuntimeError("pixel worker failed")
        return torch.from_numpy(frame).permute(2, 0, 1)

    monkeypatch.setattr(FrameReader, "_process_frame", staticmethod(fail_on_one))
    reader = FrameReader()
    with pytest.raises(RuntimeError, match="pixel worker failed"):
        with reader:
            reader.read(video, np.array([0, 1]))
    assert reader._executor is None

    monkeypatch.setattr(
        FrameReader, "_process_frame",
        staticmethod(lambda frame, _video, _index: torch.from_numpy(frame).permute(2, 0, 1)),
    )
    with reader:
        assert reader.read(video, np.array([2])).shape == (1, 3, 4, 6)


def test_frame_reader_seeks_late_random_requests_instead_of_scanning_from_zero(tmp_path, monkeypatch):
    videos = [tmp_path / "first.mp4", tmp_path / "second.mp4"]
    for video in videos:
        _video(video, count=20)
    expected = [
        _reference_frames(videos[0], np.array([18])),
        _reference_frames(videos[1], np.array([17])),
        _reference_frames(videos[0], np.array([19])),
    ]
    real_capture = cv2.VideoCapture
    captures = []

    class CaptureSpy:
        def __init__(self, path):
            self.capture = real_capture(path)
            self.grabs = 0
            self.seeks = []
            captures.append(self)

        def isOpened(self):
            return self.capture.isOpened()

        def set(self, prop, value):
            self.seeks.append((prop, value))
            return self.capture.set(prop, value)

        def grab(self):
            self.grabs += 1
            return self.capture.grab()

        def read(self):
            return self.capture.read()

        def release(self):
            self.capture.release()

    monkeypatch.setattr(cv2, "VideoCapture", CaptureSpy)
    with FrameReader(max_cached_frames=2) as reader:
        actual = [
            reader.read(videos[0], np.array([18])),
            reader.read(videos[1], np.array([17])),
            reader.read(videos[0], np.array([19])),
        ]

    assert all(torch.equal(left, right) for left, right in zip(actual, expected, strict=True))
    assert sum(capture.grabs for capture in captures) == 0
    assert all(capture.seeks for capture in captures)


def test_variable_frame_rate_reader_uses_true_decode_order_after_jumps(tmp_path, monkeypatch):
    video = tmp_path / "variable.mov"
    video.touch()
    times = np.arange(20, dtype=np.float64) / 30
    times[5:] += 0.014
    monkeypatch.setattr(data, "probe_video", lambda _video: times)

    class VariableRateCapture(_FakeCapture):
        def set(self, _prop, _value):
            pytest.fail("OpenCV frame seeking can return the wrong native frame on this timeline")

    monkeypatch.setattr(cv2, "VideoCapture", VariableRateCapture)
    with FrameReader(max_cached_frames=1, frame_size=(4, 6), jpeg_roundtrip=False) as reader:
        assert reader.read(video, np.array([12]))[0, 0, 0, 0].item() == 12
        assert reader.read(video, np.array([4]))[0, 0, 0, 0].item() == 4


@pytest.mark.parametrize("first_seek_lands_late", [False, True])
def test_sparse_variable_rate_reader_seeks_by_pts_and_reuses_overlap(
    tmp_path, monkeypatch, first_seek_lands_late,
):
    video = tmp_path / "sparse.mov"
    video.touch()
    times = np.arange(800, dtype=np.float64) / 30
    times[50:] += 0.014
    seeks, grabs = [], []

    class VariableRateCapture(_FakeCapture):
        def set(self, prop, value):
            assert prop == cv2.CAP_PROP_POS_MSEC
            seeks.append(value)
            index = int(np.searchsorted(times, value / 1000))
            self.index = 501 if first_seek_lands_late and len(seeks) == 1 else index
            return True

        def grab(self):
            grabs.append(self.index)
            return super().grab()

        def get(self, prop):
            assert prop == cv2.CAP_PROP_POS_MSEC
            return times[self.index - 1] * 1000

        def retrieve(self):
            return True, np.full((4, 6, 3), (self.index - 1) % 256, dtype=np.uint8)

    monkeypatch.setattr(cv2, "VideoCapture", VariableRateCapture)
    with FrameReader(frame_size=(4, 6), jpeg_roundtrip=False, frame_times={video: times}) as reader:
        assert reader.read(video, np.array([0, 1]))[:, 0, 0, 0].tolist() == [0, 1]
        assert reader.read(video, np.array([500, 501]))[:, 0, 0, 0].tolist() == [244, 245]
        assert reader.read(video, np.array([501, 502]))[:, 0, 0, 0].tolist() == [245, 246]
    lookbacks = [2, 4] if first_seek_lands_late else [2]
    assert seeks == [pytest.approx((times[500] - seconds) * 1000) for seconds in lookbacks]
    assert grabs[-1] == 500
    assert len(grabs) <= (122 if first_seek_lands_late else 61)


def test_sample_window_matches_pts_axis_ties_duplicates_weights_and_edges():
    frame_times = np.array([10.0, 10.02, 10.08, 10.20])
    window = sample_window(frame_times, start=0, core_steps=6, halo=2, rate=25.0)
    assert window["logical_indices"].tolist() == [0, 1, 2, 3, 4, 5]
    assert window["indices"].tolist() == [0, 1, 2, 2, 3, 3]
    assert window["times"].tolist() == pytest.approx([10, 10.04, 10.08, 10.12, 10.16, 10.20])
    assert window["core_mask"].tolist() == [True] * 6
    assert window["core_indices"].tolist() == list(range(6))
    assert window["weights"].tolist() == pytest.approx([1, 1, .5, .5, .5, .5])

    middle = sample_window(frame_times, start=3, core_steps=2, halo=2, rate=25.0)
    assert middle["logical_indices"].tolist() == [1, 2, 3, 4, 5]
    assert middle["core_mask"].tolist() == [False, False, True, True, False]
    assert middle["weights"].tolist() == pytest.approx([0, 0, .5, .5, 0])

    tied = sample_window(np.array([0.0, 0.1]), start=0, core_steps=2, halo=0, rate=20.0)
    assert tied["indices"].tolist() == [0, 0]

    sampler = WindowSampler(frame_times, rate=25.0)
    assert sampler.count == 6
    for start, core_steps, halo in ((0, 6, 2), (3, 2, 2)):
        expected = sample_window(frame_times, start, core_steps, halo, 25.0)
        actual = sampler.window(start, core_steps, halo)
        assert actual.keys() == expected.keys()
        for key in actual:
            np.testing.assert_array_equal(actual[key], expected[key])


def test_window_sampler_matches_original_algorithm_for_irregular_pts():
    rng = np.random.default_rng(20261110)
    frame_times = 1234.5 + np.cumsum(rng.uniform(0.005, 0.08, size=80))
    for rate in (7.5, 30.0, 1000.0):
        sampler = WindowSampler(frame_times, rate)
        for start in (0, 1, sampler.count // 2, sampler.count - 1):
            expected = _reference_window(frame_times, start, 13, 7, rate)
            actual = sampler.window(start, 13, 7)
            for key in expected:
                np.testing.assert_array_equal(actual[key], expected[key])
