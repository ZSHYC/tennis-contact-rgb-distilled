"""Decode one native stream for event windows and motion-ball batches."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .data import FrameReader, WindowSampler, _video_path
from .motion_ball import FRAME_SIZE as MOTION_FRAME_SIZE
from .motion_ball import native_triplets


PIXEL_WORKERS = 8


def _stack_event(cache, indices, frame_size, pin_memory):
    # TCHW API with CTHW storage preserves the event model's canonical input layout.
    output = torch.empty(
        (3, len(indices), *frame_size), dtype=torch.uint8, pin_memory=pin_memory
    ).permute(1, 0, 2, 3)
    if len(indices):
        torch.stack([cache[int(index)] for index in indices], out=output)
    return output


def _stack_motion(cache, indices, pin_memory):
    output = torch.empty(
        (len(indices), 3, *MOTION_FRAME_SIZE),
        dtype=torch.uint8,
        pin_memory=pin_memory,
    )
    if len(indices):
        torch.stack([cache[int(index)] for index in indices], out=output)
    return output


def shared_rgb_windows(
    video,
    frame_times,
    *,
    event_frame_size=None,
    jpeg_roundtrip=True,
    pin_memory=False,
):
    """Yield event windows and contiguous native motion partitions from one decode."""
    video = _video_path(Path(video).resolve())
    times = np.asarray(frame_times, dtype=np.float64)
    sampler = WindowSampler(times)
    starts = list(range(0, sampler.count, 100))
    windows = [sampler.window(start) for start in starts]
    centers = np.arange(len(times), dtype=np.int64)
    all_triplets, all_scales = native_triplets(centers, times)
    motion_uses = np.bincount(all_triplets.ravel(), minlength=len(times))
    event_uses = np.zeros(len(times), dtype=np.int64)
    for window in windows:
        np.add.at(event_uses, window["indices"], 1)

    decoder = FrameReader(frame_times={video: times})
    event_processor = FrameReader(
        frame_size=event_frame_size, jpeg_roundtrip=jpeg_roundtrip
    )
    event_frame_size = event_processor.frame_size
    motion_processor = FrameReader(frame_size=MOTION_FRAME_SIZE, jpeg_roundtrip=False)
    event_cache, motion_cache = {}, {}
    pending = deque()

    def process(raw, index):
        motion = motion_processor._process_frame(raw, video, index)
        event = (
            event_processor._process_frame(raw, video, index)
            if event_uses[index]
            else None
        )
        return motion, event

    def finish_frame():
        index, future = pending.popleft()
        motion, event = future.result()
        motion_cache[index] = motion
        if event is not None:
            event_cache[index] = event

    next_decode = native_start = 0
    with decoder, ThreadPoolExecutor(
        max_workers=PIXEL_WORKERS, thread_name_prefix="shared-rgb-pixels"
    ) as processor:
        for number, (start, event_window) in enumerate(
            zip(starts, windows, strict=True)
        ):
            if number + 1 == len(windows):
                native_stop = len(times)
            else:
                boundary = times[0] + (start + 100) / 30
                native_stop = int(np.searchsorted(times, boundary, side="left"))
            native_frames = np.arange(native_start, native_stop, dtype=np.int64)
            triplets = all_triplets[native_frames]
            scales = all_scales[native_frames]
            needed = np.unique(triplets)
            required = np.concatenate((event_window["indices"], needed))
            decode_stop = max(next_decode, int(required.max()) + 1)
            for index in range(next_decode, decode_stop):
                raw = decoder._decode(video, index)
                pending.append((index, processor.submit(process, raw, index)))
                if len(pending) == PIXEL_WORKERS:
                    finish_frame()
            while pending:
                finish_frame()
            next_decode = decode_stop

            event_rgb = _stack_event(
                event_cache,
                event_window["indices"],
                event_frame_size,
                pin_memory,
            )
            motion_rgb = _stack_motion(motion_cache, needed, pin_memory)
            compact_triplets = torch.from_numpy(
                np.searchsorted(needed, triplets).astype(np.int64, copy=False)
            )
            yield (
                event_window,
                event_rgb,
                native_frames,
                motion_rgb,
                compact_triplets,
                torch.from_numpy(scales),
            )

            np.subtract.at(event_uses, event_window["indices"], 1)
            np.subtract.at(motion_uses, triplets.ravel(), 1)
            for index in tuple(event_cache):
                if event_uses[index] == 0:
                    del event_cache[index]
            for index in tuple(motion_cache):
                if motion_uses[index] == 0:
                    del motion_cache[index]
            native_start = native_stop
    if next_decode != len(times) or native_start != len(times):
        raise RuntimeError("shared RGB stream did not consume the full native timeline")


__all__ = ["shared_rgb_windows"]
