"""Window size changes while driving, cheap capture/scaling, and the Windows speed-up code."""
import ctypes
import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np

from fsd.capture import Capture
from fsd.fast.parallel import ParallelPerception
from fsd.fast.scaler import FramePair
from fsd.params import defaults
from fsd.settings import Settings

SHOT = Path(__file__).parent / "assets" / "erlc_intersection_red.png"


def test_bgra_gives_the_same_pixels_as_bgr():
    img = cv2.imread(str(SHOT))
    for W, H in ((2560, 1369), (3838, 2052), (1920, 1027), (1280, 700)):
        screen = np.full((H + 40, W + 10, 4), 255, np.uint8)
        screen[23:23 + H, 5:5 + W, :3] = cv2.resize(img, (W, H))
        a, b = FramePair(screen[23:23 + H, 5:5 + W]), FramePair(screen[23:23 + H, 5:5 + W, :3].copy())
        assert np.array_equal(a.work, b.work) and np.array_equal(a.fine, b.fine)
        assert a.fine.flags["C_CONTIGUOUS"] and a.work.flags["C_CONTIGUOUS"]


def test_window_size_changes_with_real_workers(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    import pygame

    from fsd.ui.dashboard import Dashboard
    img = cv2.imread(str(SHOT))
    per = ParallelPerception(Settings(), use_ocr=False, lane_workers=2)
    app = types.SimpleNamespace(perception=per, settings=Settings(), proc_size=(960, 540), _last_work=None, fps=60.0)
    app.view_frame = lambda w, h: cv2.resize(app._last_work, (w, h))
    dash = Dashboard(app, 1, True)
    dash._draw_hud = lambda *a: None
    p = defaults()
    try:
        # both ways, back again, and one far bigger than the room set aside at the start
        for W, H in ((1920, 1028), (1920, 1044), (1920, 1080), (1920, 1028), (1000, 1400), (1920, 1044)):
            pair = FramePair(cv2.resize(img, (W, H)), 960, 1920)
            shape, t0, seen, pids = pair.work.shape[:2], time.perf_counter(), 0, [q.pid for q in per.procs]
            first = per.seq
            while time.perf_counter() - t0 < 40 and not (seen >= 3 and per.obj_res is not None):
                # the dashboard may draw the NEW picture while perception still shows the old size
                app._last_work, app.proc_size = pair.work, (pair.work.shape[1], pair.work.shape[0])
                if per.geo is not None and seen == 0:
                    dash._cam_surf = None
                    dash._draw_camera_view(None, w, None)
                w = per.process(pair.work, p, t=time.perf_counter(), fine=pair.fine)
                if per.lane_res is not None:
                    assert per.lane_res["shape"] == shape and per.lane_res["seq"] > first
                    seen = len({per.lane_res["seq"]} | getattr(per, "_seen", set()))
                    per._seen = {per.lane_res["seq"]} | getattr(per, "_seen", set())
                dash._cam_surf = None
                dash._draw_camera_view(None, w, None)
                time.sleep(0.01)
            per._seen = set()
            assert per.error == "" and seen >= 3 and per.obj_res["frame_shape"] == shape
            assert per.alive() and (not pids or pids == [q.pid for q in per.procs])      # no worker restart
        assert per.size_changes == 5
    finally:
        per.close()
        pygame.quit()


def test_capture_copies_only_wanted_frames_and_survives_a_dead_dxcam(monkeypatch):
    made = []

    class Cam:
        def __init__(self):
            self.n = 0
            made.append(self)

        def start(self, **k): pass

        def stop(self): pass

        def get_latest_frame(self):
            if len(made) == 1 and self.n >= 5:
                return None                      # what dxcam does after its own thread died
            self.n += 1
            time.sleep(0.005)
            return np.zeros((4, 4, 4), np.uint8)

    monkeypatch.setitem(sys.modules, "dxcam", types.SimpleNamespace(create=lambda **k: Cam()))
    monkeypatch.setattr(Capture, "_run_mss", lambda self: (_ for _ in ()).throw(RuntimeError("no mss")))
    c = Capture(0, 60).start()
    try:
        last, got, t0 = 0, 0, time.perf_counter()
        while got < 20 and time.perf_counter() - t0 < 10:
            _, _, seq = c.latest()
            if seq != last:
                last, got = seq, got + 1
                time.sleep(0.06)                 # a slow loop
            time.sleep(0.001)
        assert got == 20 and len(made) >= 2      # it reconnected
        assert c._seq <= got + 3                 # and didn't copy frames nobody used
    finally:
        c.stop()


def _windows_winput(monkeypatch, calls, reject=()):
    """Run the Windows half of winput.py against a pretend Windows."""
    class Fn:
        def __init__(self, name): self.name = name

        def __call__(self, *a):
            if self.name == "SetProcessInformation":
                st = a[2]._obj
                calls.append((a[1], st.Version, st.ControlMask, st.StateMask, a[3]))
                return 0 if st.ControlMask in reject else 1
            if self.name == "SetPriorityClass":
                calls.append(("prio", a[1]))
                return 1
            if self.name == "GetForegroundWindow":
                return calls.fg
            if self.name == "GetCurrentProcessId":
                return 77
            if self.name == "GetWindowThreadProcessId":
                a[1]._obj.value = 77 if a[0] == 1 else 5
                return 1
            if self.name == "GetWindowTextLengthW":
                calls.append(("title", a[0]))
                return 6
            if self.name == "GetWindowTextW":
                a[1].value = "Roblox"
            return 1

    class Dll:
        def __init__(self, *a, **k): self.f = {}

        def __getattr__(self, n): return self.__dict__["f"].setdefault(n, Fn(n))

    monkeypatch.setattr(sys, "platform", "win32")
    for n, v in {"WinDLL": Dll, "WINFUNCTYPE": ctypes.CFUNCTYPE, "windll": Dll(),
                 "get_last_error": lambda: 87}.items():
        monkeypatch.setattr(ctypes, n, v, raising=False)
    src = Path(__file__).parents[1] / "fsd" / "winput.py"
    mod = types.ModuleType("fsd.winput_win")
    mod.__package__ = "fsd"
    monkeypatch.setitem(sys.modules, "fsd.winput_win", mod)
    exec(compile(src.read_text(encoding="utf-8"), str(src), "exec"), mod.__dict__)
    return mod


class _Calls(list):
    fg = 1


def test_boost_and_own_window_never_asked(monkeypatch):
    calls = _Calls()
    m = _windows_winput(monkeypatch, calls)
    assert m.boost_process() == "throttling off, priority above normal"
    assert calls == [(4, 1, 5, 0, 12), ("prio", 0x8000)]
    calls.clear()
    assert not m.roblox_focused() and calls == []      # our own window: its title is never requested
    calls.fg = 2
    assert m.roblox_focused() and m.roblox_focused() and calls == [("title", 2)]
    calls.clear()
    old = _windows_winput(monkeypatch, calls, reject=(5,))     # Windows 10: no timer bit
    assert old.boost_process().startswith("throttling off (speed only)")
