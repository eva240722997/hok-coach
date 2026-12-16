"""Read frames, or one cropped region, of a video at a fixed rate, as numpy arrays."""

from __future__ import annotations

import subprocess
from collections.abc import Iterator
from pathlib import Path

import numpy as np

Box = tuple[int, int, int, int]  # x, y, w, h in source pixels


def read_crops(src: Path, box: Box, fps: float, start_s: float = 0, end_s: float | None = None) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (video_time_s, BGR crop) at `fps` frames per second."""
    x, y, w, h = box
    cmd = ["ffmpeg", "-v", "error", "-ss", str(start_s)]
    if end_s is not None:
        cmd += ["-to", str(end_s)]
    # round=up makes frame i the one at i / fps. ffmpeg's default (near) gives the last frame
    # of the half period after it, so at one frame per 30 s every time was 15 s too early.
    # Convert to BGR before cropping: on the video's own pixel format ffmpeg rounds odd
    # crop sizes and offsets down to even, and the frames would no longer be w x h.
    cmd += ["-i", str(src), "-vf", f"fps={fps}:round=up,format=bgr24,crop={w}:{h}:{x}:{y}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    assert proc.stdout is not None
    size = w * h * 3
    i = 0
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield start_s + i / fps, np.frombuffer(buf, np.uint8).reshape(h, w, 3).copy()
            i += 1
    finally:
        proc.kill()  # the caller may stop early; without this ffmpeg complains about the closed pipe
        proc.stdout.close()
        proc.wait()


def read_frames(src: Path, fps: float, start_s: float = 0, end_s: float | None = None) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (video_time_s, whole BGR frame) at `fps` frames per second."""
    from . import library  # here, not at the top: library is heavier than this module's other users need

    info = library.probe(src)
    yield from read_crops(src, (0, 0, info.width, info.height), fps, start_s, end_s)


def frame_at(src: Path, t: float) -> np.ndarray:
    """The whole BGR frame at `t` seconds."""
    from . import library

    info = library.probe(src)
    cmd = ["ffmpeg", "-v", "error", "-ss", str(t), "-i", str(src), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    if len(raw) < info.width * info.height * 3:
        raise ValueError(f"no frame at {t} s in {src}")
    return np.frombuffer(raw, np.uint8).reshape(info.height, info.width, 3).copy()
