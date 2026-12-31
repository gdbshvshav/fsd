"""Screen capture on its own thread. Always hands out the newest frame (BGR).

Uses dxcam (DXGI desktop duplication, fast on Windows) and falls back to mss.
A file/folder source is supported for replays and tests.
"""
from __future__ import annotations

import threading
import os
import time
from pathlib import Path

import cv2
import numpy as np


class Capture:
    def __init__(self, monitor: int = 0, fps: int = 60):
        self.monitor = monitor
        self.fps = fps
        self._frame: np.ndarray | None = None
        self._stamp = 0.0
        self._seq = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.backend = "none"
        self.error = ""
        # A full-screen copy is 15 MB (2560x1440) to 33 MB (4K). Only make one when somebody is
        # going to use it: latest() asks for the next frame, the capture thread then fetches the
        # newest one. A loop that keeps up asks ahead (no waiting); a slow one asks when it is
        # ready, so it never works on a frame that got old in the meantime.
        self._want = threading.Event()
        self._want.set()
        self._served = 0
        self._served_t = 0.0
        self._gap = 1.0
        self.captured_fps = 0.0
        self._n, self._n_t = 0, time.perf_counter()

    def start(self) -> "Capture":
        self._thread = threading.Thread(target=self._run, name="capture", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def latest(self) -> tuple[np.ndarray | None, float, int]:
        """Newest frame - may have 4 channels (BGRA); use bgr() or FramePair to get BGR."""
        with self._lock:
            out = self._frame, self._stamp, self._seq
            if self._seq != self._served:
                now = time.perf_counter()
                self._gap = 0.8 * self._gap + 0.2 * min(1.0, now - self._served_t)
                self._served, self._served_t = self._seq, now
                if self._gap < 1.5 / self.fps:
                    self._want.set()
            else:
                self._want.set()
        return out

    def _wait_wanted(self) -> bool:
        """Capture thread: wait until a frame is wanted (or 0.25 s, so there's always a recent one)."""
        self._want.wait(0.25)
        self._want.clear()
        return not self._stop.is_set()

    def _publish(self, frame: np.ndarray) -> None:
        with self._lock:
            self._frame = frame
            self._stamp = time.perf_counter()
            self._seq += 1
            self._n += 1
            if self._stamp - self._n_t >= 1.0:
                self.captured_fps = self._n / (self._stamp - self._n_t)
                self._n, self._n_t = 0, self._stamp

    def _run(self) -> None:
        """Keeps capturing no matter what: Roblox going fullscreen, alt-tab, display
        changes. If one method breaks it switches to the other and keeps retrying."""
        use_dx = True
        while not self._stop.is_set():
            try:
                if use_dx:
                    self._run_dxcam()
                else:
                    self._run_mss()
            except Exception as e:  # noqa: BLE001
                self.error = f"{'dxcam' if use_dx else 'mss'} stopped ({e}); retrying"
                use_dx = not use_dx
                time.sleep(0.5)

    def _run_dxcam(self) -> None:
        import dxcam  # type: ignore

        # BGRA = dxcam's own buffer, no colour conversion. Converting EVERY 4K frame (60 a second,
        # most never used) cost a big share of a core; FramePair drops the 4th channel only for
        # the frames we actually process, after shrinking them.
        cam = dxcam.create(output_idx=self.monitor, output_color="BGRA")
        if cam is None:
            raise RuntimeError("dxcam.create returned None")
        cam.start(target_fps=self.fps, video_mode=True)
        self.backend = "dxcam"
        try:
            empty = 0
            while self._wait_wanted():
                f = cam.get_latest_frame()
                if f is not None:
                    self._publish(f)
                    empty = 0
                    continue
                # None = dxcam's own thread died (display mode change...). It then returns None
                # at once, forever: don't spin on it, start over.
                empty += 1
                self._want.set()
                time.sleep(0.02)
                if empty > 25:
                    raise RuntimeError("no frames")
        finally:
            cam.stop()

    def _run_mss(self) -> None:
        import mss  # type: ignore

        self.backend = "mss"
        period = 1.0 / self.fps
        with mss.mss() as sct:
            mon = sct.monitors[self.monitor + 1] if len(sct.monitors) > self.monitor + 1 else sct.monitors[1]
            while self._wait_wanted():
                t0 = time.perf_counter()
                self._publish(np.asarray(sct.grab(mon)))      # BGRA, see FramePair
                dt = time.perf_counter() - t0
                if dt < period:
                    time.sleep(period - dt)


class FileSource:
    """Plays images from a folder (or one image) as if they were the screen."""

    def __init__(self, path: str | Path, fps: float = 10.0, loop: bool = True):
        p = Path(path)
        exts = {".png", ".jpg", ".jpeg", ".bmp"}
        self.files = sorted(f for f in (p.iterdir() if p.is_dir() else [p]) if f.suffix.lower() in exts)
        self.fps = fps
        self.loop = loop
        self.i = 0
        self._t0 = time.perf_counter()
        self.backend = "file"
        self.error = "" if self.files else f"no images in {p}"
        self._cache: dict[int, np.ndarray] = {}

    def start(self) -> "FileSource":
        return self

    def stop(self) -> None:
        pass

    def latest(self):
        if not self.files:
            return None, 0.0, 0
        tick = int((time.perf_counter() - self._t0) * self.fps)
        idx = tick % len(self.files) if self.loop else min(tick, len(self.files) - 1)
        if idx not in self._cache:
            img = cv2.imread(str(self.files[idx]))
            if img is not None and img.shape[1] != 1920 and not os.environ.get("FSD_REPLAY_NATIVE"):
                img = cv2.resize(img, (1920, int(img.shape[0] * 1920 / img.shape[1])))
            self._cache = {idx: img}
        return self._cache[idx], time.perf_counter(), tick + 1


def bgr(frame: np.ndarray) -> np.ndarray:
    """3-channel contiguous copy/view of a captured frame (drops alpha)."""
    if frame is not None and frame.ndim == 3 and frame.shape[2] == 4:
        return np.ascontiguousarray(frame[:, :, :3])
    return frame
