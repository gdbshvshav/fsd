"""ER:LC FSD application: wires capture -> perception -> planner -> controls,
plus hotkeys, recorder, learning and the dashboard.

Threads:
  capture   newest screen frame (dxcam)
  control   perception + planning + control, as fast as frames arrive (~30-60 Hz)
  actuator  W/A/S/D key timing at 60 Hz
  ocr       speedometer / speed-limit reading
  learner   Gemini / Groq / replay tests
  keyhook   your keyboard (F1, Q/E, takeover)
  main      dashboard (pygame)
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

# numpy's maths library starts a thread per core in EVERY process; our arrays are tiny, so those
# threads only take cores from each other. Must be set before numpy loads; the workers inherit it.
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from .capture import Capture, FileSource
from .control.camera_aim import CameraAim
from .control.controllers import LateralController, SpeedController
from .drive.driver import Driver
from .params import ROOT as _ROOT
from .learning.learner import Learner
from .learning.recorder import Recorder, TrainingRecorder
from .notify import BLUE, GREY, ORANGE, discord
from .params import ParamStore
from .fast.scaler import FramePair
from .perception.calibrate import apply as apply_calibration
from .perception.calibrate import auto_calibrate
from .planning.planner import Planner
from .settings import Settings
from .ui.draw_debug import annotate
from .updater import RESTART_CODE, Updater
from .winput import VK, Actuator, InputMonitor, boost_process, roblox_client_rect, roblox_focused
from .world import Mode, Plan, World

LOG_DIR = Path(__file__).resolve().parent.parent / "data" / "logs"


def log_error(where: str) -> str:
    """Append the current exception to data/logs/errors.log; returns a one-line summary."""
    import traceback
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    tb = traceback.format_exc()
    with open(LOG_DIR / "errors.log", "a", encoding="utf-8") as f:
        f.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {where} ===\n{tb}")
    last = tb.strip().splitlines()[-1] if tb.strip() else "unknown error"
    try:
        from .notify import RED, discord
        discord().embed(f"Error in {where}", f"```{tb[-1800:]}```", RED)
    except Exception:  # noqa: BLE001
        pass
    return last[:120]


class StageTimer:
    """Smoothed milliseconds per part of one control step (goes into every report)."""

    def __init__(self):
        self.ms: dict[str, float] = {}
        self._t = time.perf_counter()

    def start(self) -> None:
        self._t = time.perf_counter()

    def mark(self, name: str) -> None:
        """Time since the previous mark belongs to `name`."""
        now = time.perf_counter()
        self.put(name, (now - self._t) * 1000)
        self._t = now

    def put(self, name: str, ms: float) -> None:
        old = self.ms.get(name)
        self.ms[name] = ms if old is None else 0.95 * old + 0.05 * ms


@dataclass
class Snapshot:
    world: World | None = None
    plan: Plan | None = None
    engaged: bool = False
    debug_img: np.ndarray | None = None
    status: dict = field(default_factory=dict)
    training_on: bool = False
    training_count: int = 0


class App:
    def __init__(self, source: str | None = None, dry_run: bool = False):
        self.boost = boost_process()             # Windows: don't slow us down behind the game
        cv2.setNumThreads(2)                     # the heavy vision has its own processes
        sys.setswitchinterval(0.001)             # the driving loop gets Python back from the dashboard in 1 ms, not 5
        self.timer = StageTimer()
        self.ui_fps = self.ui_draw_ms = 0.0      # filled in by the dashboard
        self.settings = Settings.load()
        self.store = ParamStore()
        self.store.vehicle = self.settings.vehicle
        self.dry_run = dry_run
        self.capture = FileSource(source, fps=float(os.environ.get("FSD_REPLAY_FPS", "10"))) if source \
            else Capture(self.settings.monitor, self.settings.capture_fps)
        # 60 fps, no-GPU-needed vision; YOLO only adds extra detail when a GPU is there
        # vision spread over several CPU cores (separate processes) -> 60 fps on normal PCs;
        # falls back to one process automatically
        from .fast.parallel import make_perception
        self.perception = make_perception(self.settings, on_calibrated=self.settings.save,
                                          use_detector=bool(os.environ.get("FSD_YOLO")) and self._want_yolo())
        self.planner = Planner()
        self.lat = LateralController()
        self.lon = SpeedController()
        self.driver = Driver()
        self.planner.turns.model = self.driver.turning
        self._load_learned()
        from .gamepad import make_actuator
        self._input_msgs: list[str] = []
        self.actuator = make_actuator(self.settings.input_mode if not self.dry_run else "keyboard",
                                      log=self._input_msgs.append)
        self.actuator.ret_scale = self.driver.steer_check.ret_scale   # this car's learned spring-back
        self.camera = CameraAim()
        self.recorder = Recorder()
        self.recorder.on_saved = self._scenario_saved
        self.trainrec = TrainingRecorder()
        self.engaged = False
        self.learner = Learner(self.store, self.settings, lambda: self.engaged, self.camera)
        for m in self._input_msgs:
            self.learner.say(m)
        if getattr(self.settings, "calibration_reset", ""):
            self.learner.say(f"Camera calibration was broken ({self.settings.calibration_reset}) - reset to the "
                             "default. Drive straight in a marked lane and it re-measures itself.")
            self.settings.save()
        from .report import Reporter
        self.reporter = Reporter(self)
        self.restart_wanted = False      # set by the updater; the dashboard then closes for a restart
        self.updater = Updater(self.learner.say, self._idle, self._request_restart)
        self.dev_view = False
        self._snap = Snapshot()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.prompt_open = False
        self.prompt_since = 0.0
        self.ui_visible = True
        self.want_debug_img = False
        self.pending_scenario = None
        self.calib_frames: list[np.ndarray] | None = None
        self.fps = 0.0
        self.game_rect: tuple[int, int, int, int] | None = None   # Roblox game area on screen
        self.ui_rect: tuple[int, int, int, int] | None = None     # our own dashboard window
        self.proc_size = (1920, 1080)
        self._rect_t = 0.0
        self.paused_reason = ""
        self._last_tune = time.perf_counter()
        self._force_camera = False
        self._camera_until = 0.0
        handlers = {
            VK[self.settings.engage_key]: self.toggle_engage,
            VK[self.settings.turn_left_key]: lambda: self.turn("left"),
            VK[self.settings.turn_right_key]: lambda: self.turn("right"),
            VK[self.settings.record_key]: self.toggle_training,
            VK[self.settings.camera_key]: self.aim_camera,
            VK["F4"]: self.start_calibration,
            VK["F5"]: lambda: self.updater.update_now() if roblox_focused() else None,
            VK["F6"]: self.rollback,
            VK["F7"]: self.open_prompt,
            VK["F9"]: self.toggle_ui,
            VK["F8"]: self.toggle_dev_view,
            VK["F10"]: self.send_report,
        }
        self.inputs = InputMonitor(handlers, self._driver_key)

    # ------------------------------------------------------------------ hotkeys
    # ------------------------------------------------------------------ learned driving values
    def _learned_path(self):
        return _ROOT / "data" / "learned" / f"drive_{self.store.vehicle or 'default'}.json"

    def _load_learned(self) -> None:
        import json
        try:
            self.driver.restore(json.loads(self._learned_path().read_text()))
        except (OSError, ValueError):
            pass

    def _save_learned(self) -> None:
        import json
        try:
            path = self._learned_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(self.driver.learned(), indent=1))
        except (OSError, TypeError, ValueError):
            pass

    def _idle(self) -> bool:
        """True when a restart wouldn't interrupt anything."""
        return not (self.engaged or self.prompt_open or self.trainrec.on or self.learner.busy)

    def _request_restart(self) -> None:
        self.restart_wanted = True

    def toggle_engage(self) -> None:
        if self.restart_wanted:
            return
        if self.engaged:
            self.disengage("F1")
            return
        if not self.dry_run and not roblox_focused():
            self.learner.say("Click into Roblox first, then press F1.")
            return
        self.planner.reset()
        self.lat.reset()
        self.lon.reset()
        self.driver.reset()
        self.engaged = True
        self.actuator.set_enabled(not self.dry_run)
        self.learner.say("FSD engaged" + (" (dry run: no keys pressed)" if self.dry_run else ""))
        w = self._snap.world
        discord().embed("FSD engaged", "", BLUE, [
            ("Speed", f"{w.speed_kph:.0f} kph" if w else "-", True),
            ("Params", f"v{self.store.version}", True), ("Vehicle", self.store.vehicle, True)])

    def disengage(self, why: str) -> None:
        if not self.engaged:
            return
        self.engaged = False
        self.actuator.set_enabled(False)
        speed = self._snap.world.speed_kph if self._snap.world else 0.0
        self.learner.say(f"Disengaged ({why})")
        plan = self._snap.plan
        self._save_learned()
        q = self.driver.tel.quality(60.0)
        fields = [("Speed", f"{speed:.0f} kph", True),
                  ("Was doing", f"{plan.mode.value}: {plan.reason}" if plan else "-", True)]
        if q:
            fields += [("Lane error (last 60 s)", f"avg {q['lat_err_mean']:.2f} m · max {q['lat_err_max']:.2f} m", True),
                       ("Steering reversals", f"{q['steer_reversals_per_s']:.1f}/s", True),
                       ("Lanes lost", f"{q['lane_dropout'] * 100:.0f}% of the time", True)]
        st = self.driver.status()
        if st.get("cam_lag") is not None:
            fields.append(("Camera lag learned", f"{st['cam_lag']:.2f} s", True))
        fields.append(("Pedal map", st.get("pedal_map", "default")[:200], False))
        discord().embed(f"Disengaged: {why}", "Saving the last 30 s for review." if (why == "takeover" or speed > 5)
                        else "", ORANGE if why != "F1" else GREY, fields)
        q = self.driver.tel.quality()
        if q:
            self.learner.say(f"Last 20 s: lane error avg {q['lat_err_mean']:.2f} m, max {q['lat_err_max']:.2f} m, "
                             f"steering reversals {q['steer_reversals_per_s']:.1f}/s")
        if why != "F1" or speed > 5:
            try:
                self.reporter.report(f"disengage {why}", f"{plan.mode.value}: {plan.reason}" if plan else "",
                                     auto=True)
            except Exception:  # noqa: BLE001
                pass
        if why == "takeover" or speed > 5:
            try:
                self.driver.tel.dump_csv(_ROOT / "data" / "logs")
            except OSError:
                pass
            self.recorder.trigger(time.perf_counter(), why, {"params_version": self.store.version,
                                                              "vehicle": self.store.vehicle})

    def _driver_key(self, vk: int) -> None:
        # runs inside the keyboard hook: keep it tiny
        if self.engaged:
            threading.Thread(target=self.disengage, args=("takeover",), daemon=True).start()

    def turn(self, direction: str) -> None:
        # your Q/E press also toggled the game's blinker
        self.planner.auto.blinker.driver_pressed(direction)
        msg = self.planner.turns.press(direction, time.perf_counter())
        self.learner.say(msg)

    def toggle_dev_view(self) -> None:
        self.dev_view = not self.dev_view
        self.learner.say("Developer view ON (lines, boxes, numbers)" if self.dev_view else "Developer view off")

    def send_report(self) -> None:
        self.learner.say("Making a report of the last 30 s (F10)...")
        self.reporter.report("F10 pressed")

    def toggle_training(self) -> None:
        on = self.trainrec.toggle()
        self.learner.say("Training recorder ON - just drive normally" if on else
                         f"Training recorder OFF ({self.trainrec.count} frames). Run label/review/train when ready.")

    def aim_camera(self) -> None:
        self._force_camera = True
        self.learner.say("Lining up the camera once (F3). It won't move again by itself.")

    def start_calibration(self) -> None:
        self.calib_frames = []
        self.learner.say("Calibrating: hold a straight line in the middle of your lane...")

    def toggle_ui(self) -> None:
        self.ui_visible = not self.ui_visible

    def rollback(self) -> None:
        v = self.store.rollback()
        self.learner.say(f"Rolled back to params v{v}")
        discord().embed(f"Settings rolled back to v{v}", "You pressed F6.", ORANGE)

    def open_prompt(self) -> None:
        if self.pending_scenario is not None:
            self.prompt_open = True
            self.prompt_since = time.perf_counter()

    def _scenario_saved(self, d) -> None:
        self.pending_scenario = d
        self.prompt_open = True
        self.prompt_since = time.perf_counter()
        self.learner.say(f"Saved last 30 s ({d.name}). Press F7 / click the dashboard to say what went wrong.")

    def submit_note(self, note: str) -> None:
        self.prompt_open = False
        if self.pending_scenario is not None:
            self.learner.diagnose(self.pending_scenario, note)
            self.pending_scenario = None

    # ------------------------------------------------------------------ frames
    MAX_W = 1920

    def crop_game(self, frame: np.ndarray) -> np.ndarray:
        """Just the Roblox game area (no taskbar / other windows), with our own
        dashboard blacked out so FSD never reads its own text or drawings."""
        now = time.perf_counter()
        if not isinstance(self.capture, FileSource) and now - self._rect_t > 1.0:
            self._rect_t = now
            self.game_rect = roblox_client_rect()
        H, W = frame.shape[:2]
        x0 = y0 = 0
        r = self.game_rect
        if r is not None:
            x, y, w, h = r
            if x >= 0 and y >= 0 and x + w <= W and y + h <= H and w > 200 and h > 200:
                frame = frame[y:y + h, x:x + w]
                x0, y0 = x, y
        # where our own dashboard sits inside this picture (blacked out later on the SMALL
        # pictures - copying a 4K frame just to paint a box cost ~10 ms a frame)
        self._ui_in_crop = None
        if self.ui_rect is not None and not isinstance(self.capture, FileSource) \
                and not getattr(self, "ui_capture_hidden", False):
            ux, uy, uw, uh = self.ui_rect
            ux, uy = ux - x0, uy - y0
            fh, fw = frame.shape[:2]
            a, b = max(0, ux), max(0, uy)
            c, d = min(fw, ux + uw), min(fh, uy + uh)
            if c > a and d > b:
                self._ui_in_crop = (a / fw, b / fh, c / fw, d / fh)
        return frame

    def prep(self, frame: np.ndarray) -> FramePair:
        """Roblox area only, our window blacked out, then a ~960 px work picture
        (lanes, obstacles, car outline) and a ~1920 px one (lamps, speedometer)."""
        pair = FramePair(self.crop_game(frame), work_w=960, fine_w=1920)
        r = getattr(self, "_ui_in_crop", None)
        if r is not None:
            for img in (pair.work, pair.fine):
                if img is None:
                    continue
                h, w = img.shape[:2]
                img[int(r[1] * h):int(r[3] * h), int(r[0] * w):int(r[2] * w)] = 0
        self.proc_size = (pair.work.shape[1], pair.work.shape[0])
        self._last_work = pair.work
        return pair

    @staticmethod
    def _want_yolo() -> bool:
        """YOLO only when a CUDA GPU is usable; on a CPU it would just steal time."""
        try:
            import torch
            return bool(torch.cuda.is_available())
        except Exception:  # noqa: BLE001
            return False

    def view_frame(self, width: int, height: int) -> np.ndarray | None:
        """Newest game picture sized for the dashboard (called 60x a second by the UI)."""
        work = getattr(self, "_last_work", None)
        if work is None:
            frame, _, _ = self.capture.latest()
            if frame is None:
                return None
            frame = self.crop_game(frame)
            k = max(1, int(frame.shape[1] / width / 1.5))
            work = frame[::k, ::k] if k > 1 else frame
            if work.ndim == 3 and work.shape[2] == 4:
                work = np.ascontiguousarray(work[:, :, :3])
        key = (id(work), width, height)
        if getattr(self, "_view_key", None) != key:
            # the ~960 px picture FSD already made: no 4K resize 60 times a second
            self._view_img = cv2.resize(work, (width, height), interpolation=cv2.INTER_LINEAR)
            self._view_key = key
        return self._view_img

    # ------------------------------------------------------------------ control loop
    def snapshot(self) -> Snapshot:
        with self._lock:
            return self._snap

    def _finish_calibration(self, frames) -> None:
        fields, msg = auto_calibrate(frames, self.settings.calibration, self.store["lane_width_m"])
        if fields:
            apply_calibration(self.settings.calibration, fields)
            self.settings.save()
            if hasattr(self.perception, "_apply_cal"):
                self.perception._apply_cal(dict(fields), "")   # parallel engine: tell the workers too
            else:
                self.perception.geo = None           # rebuild geometry with the new calibration
        self.learner.say(msg)

    def _row(self, w: World, plan: Plan, steer: float, pedal: float) -> dict:
        keys = [k for k in ("W", "A", "S", "D", "Q", "E") if self.inputs.is_down(k)]
        return {
            "engaged": self.engaged, "speed": round(w.speed_kph, 2), "speed_valid": w.speed_valid,
            "limit": w.speed_limit_kph, "target": round(plan.target_speed_kph, 2), "mode": plan.mode.value,
            "reason": plan.reason, "steer": round(steer, 3), "pedal": round(pedal, 3),
            "light": w.signal.state.value, "light_d": round(min(w.signal.distance, 999), 1),
            "stop_line": round(min(w.stop_line_dist, 999), 1), "stop_sign": round(min(w.stop_sign_dist, 999), 1),
            "crosswalk": round(min(w.crosswalk_dist, 999), 1), "lane_conf": round(w.lanes.conf, 2),
            "lane_off": round(w.lanes.offset, 2), "lane_head": round(w.lanes.heading, 3),
            "yaw": round(w.yaw_rate, 3), "keys": keys, "turn": plan.turn_pending,
            "emergency": w.emergency_near,
        }

    def _tune_stats(self) -> dict:
        rows = [r for r in self.recorder.rows if r.get("engaged")]
        if len(rows) < 100:
            return {}
        steer = np.array([r["steer"] for r in rows])
        err = np.array([r["target"] - r["speed"] for r in rows])
        modes = {}
        for r in rows:
            modes[r["mode"]] = modes.get(r["mode"], 0) + 1
        return {
            "seconds": round(rows[-1]["t"] - rows[0]["t"], 1),
            "lane_offset_std_m": round(float(np.std([r["lane_off"] for r in rows])), 3),
            "steer_jerk": round(float(np.mean(np.abs(np.diff(steer)))), 4),
            "steer_sign_flips_per_min": round(float(np.sum(np.diff(np.sign(steer)) != 0)) /
                                              max(1, (rows[-1]["t"] - rows[0]["t"]) / 60), 1),
            "speed_error_mean_kph": round(float(np.mean(err)), 2),
            "speed_error_abs_kph": round(float(np.mean(np.abs(err))), 2),
            "hard_brakes": int(np.sum(np.array([r["pedal"] for r in rows]) < -0.7)),
            "mean_lane_conf": round(float(np.mean([r["lane_conf"] for r in rows])), 2),
            "mode_share": {k: round(v / len(rows), 2) for k, v in modes.items()},
        }

    def control_loop(self) -> None:
        """Never dies: if anything inside errors, log it, let go of the keys and carry on."""
        fails = 0
        while not self._stop.is_set():
            try:
                self._control_loop_inner()
            except Exception:  # noqa: BLE001
                fails += 1
                err = log_error("control loop")
                self.actuator.release_all()
                self.learner.say(f"recovered from an error ({err}) - see data/logs/errors.log")
                try:
                    self.reporter.report("error", err, auto=True)
                except Exception:  # noqa: BLE001
                    pass
                if self.engaged and fails >= 3:
                    self.disengage("errors")
                time.sleep(0.2)

    def _control_loop_inner(self) -> None:
        last_seq = -1
        last_t = time.perf_counter()
        last_dbg = 0.0
        frames_n, fps_t = 0, time.perf_counter()
        dbg = None
        tm = self.timer
        tm.start()
        step_t, cpu_t = time.perf_counter(), time.thread_time()
        while not self._stop.is_set():
            frame, stamp, seq = self.capture.latest()
            if frame is None or seq == last_seq:
                time.sleep(0.002)
                continue
            last_seq = seq
            tm.mark("wait")
            tm.put("capture_age", (time.perf_counter() - stamp) * 1000)
            self.capture_size = frame.shape[1], frame.shape[0]
            pair = self.prep(frame)
            frame = pair.work
            tm.mark("prep")
            now = time.perf_counter()
            dt = min(0.5, now - last_t)
            last_t = now
            p = self.store.snapshot()

            w = self.perception.process(frame, p, t=now, fine=pair.fine)
            tm.mark("process")
            new_core = p.get("drive_core", 1.0) > 0.5
            if new_core:
                # filtered speed / yaw / lanes (see fsd/drive); the vision uses our yaw next frame
                self.driver.sense(w, p, now, self.actuator.steer_obs.s, lanes_key=w.lanes_t or None,
                                  observer=self.actuator.steer_obs)
                self.actuator.ret_scale = self.driver.steer_check.ret_scale
                self.perception.yaw_hint = w.yaw_rate
            self.actuator.speed_kph = w.speed_kph

            tm.mark("driver")
            # pause (don't steer) if Roblox lost focus, so keys never go to another app
            focused = self.dry_run or isinstance(self.capture, FileSource) or roblox_focused()
            active = self.engaged and focused
            if self.engaged:
                want = active and not self.dry_run
                if want != self.actuator.enabled:
                    self.actuator.set_enabled(want)
            self.paused_reason = "" if focused or not self.engaged else "Paused: Roblox isn't the active window"

            self.planner.frame = frame
            plan = self.planner.step(w, p, active, now)
            tm.mark("planner")
            # turn signals FSD decided on (lane change, merge, chosen turn): tap Q / E
            for key in self.planner.auto.blinker.pop_taps():
                if active:
                    self.actuator.tap(key)
                    self.learner.say(f"Blinker: {key} ({self.planner.auto.blinker.state or 'off'})")
            if active and self.fps and self.fps < 8 and plan.target_speed_kph > 30:
                plan.target_speed_kph = 30.0         # PC can't keep up: drive slowly
                plan.alert = f"Slow: only {self.fps:.0f} checks/s - capped at 30 km/h"
            steer = pedal = 0.0
            if active:
                if new_core:
                    steer, pedal = self.driver.act(w, plan, p, dt, now)
                else:
                    self.lat.observe(now, w.speed_kph, self.actuator.steer_obs.s, w.yaw_rate, p, w.lanes.conf > 0.4)
                    steer = self.lat.step(w, plan, p, dt)
                    pedal = self.lon.step(w, plan, p, dt)
                self.actuator.set_steer_model(p["steer_rise_per_s"], p["steer_return_per_s"])
                self.actuator.allow_reverse = bool(plan.reverse)
                self.actuator.command(steer, pedal)
                if plan.mode == Mode.FAULT and w.speed_kph < 2:
                    self.disengage("lost road")
            plan.steer, plan.pedal = steer, pedal
            self.reporter.add(now, w, plan, steer, pedal)
            if self.paused_reason:
                plan.alert = self.paused_reason

            # camera: NEVER moved automatically. Only when you press F3 it lines the
            # camera up once (a short burst of small nudges for ~1.5 s), then leaves it alone.
            if self._camera_until > now:
                self.camera.update(w, p, True, frame.shape[1], frame.shape[0], force=True)
            elif self._force_camera:
                self._force_camera = False
                self._camera_until = now + 1.5

            # calibration capture
            if self.calib_frames is not None:
                self.calib_frames.append(frame.copy())
                if len(self.calib_frames) >= 20:
                    frames, self.calib_frames = self.calib_frames, None
                    threading.Thread(target=self._finish_calibration, args=(frames,), daemon=True).start()

            # recording
            self.recorder.add(now, frame, self._row(w, plan, steer, pedal))
            self.trainrec.add(now, frame, w.speed_kph)
            if self.prompt_open and now - self.prompt_since > 120:
                self.submit_note("")
            if active and now - self._last_tune > 60:
                self._last_tune = now
                stats = self._tune_stats()
                if stats:
                    self.learner.tune(stats)

            # debug picture only for the old map view's camera thumbnail
            if self.want_debug_img and now - last_dbg > 0.25:
                last_dbg = now
                try:
                    small = annotate(frame, w, self.perception, plan)
                    dbg = cv2.resize(small, (640, int(small.shape[0] * 640 / small.shape[1])),
                                     interpolation=cv2.INTER_AREA)
                except Exception:  # noqa: BLE001 - a picture for the dashboard must never stop the driving
                    dbg = None

            frames_n += 1
            if now - fps_t > 1.0:
                self.fps = frames_n / (now - fps_t)
                frames_n, fps_t = 0, now
            st = self.perception.status()
            if self.actuator.stale and self.engaged:
                st["warn"] = "keys released: commands too slow"
            for m in self.perception.messages:
                self.learner.say(m)
            for m in self.driver.sup.pop_messages():
                self.learner.say(m)
            self.driver.loop_fps = self.fps or None
            self.perception.messages.clear()
            st.update({"fps": self.fps, "params": self.store.version, "log": list(self.learner.log)})
            st.update(self.driver.status())
            st["road_kind"] = self.planner.road_kind
            st["stages_ms"] = dict(tm.ms)
            if self.learner.busy:
                st["log"] = st["log"] + [self.learner.busy]
            with self._lock:
                self._snap = Snapshot(w, plan, self.engaged, dbg, st, self.trainrec.on, self.trainrec.count)
            tm.mark("rest")
            t_end, c_end = time.perf_counter(), time.thread_time()
            tm.put("total", (t_end - step_t) * 1000)
            tm.put("cpu", (c_end - cpu_t) * 1000)
            step_t, cpu_t = t_end, c_end

    def perf_status(self) -> dict:
        """Where the time goes, for status.json and summary.txt in the reports."""
        try:
            st = self.perception.status()
        except Exception:  # noqa: BLE001
            st = {}
        return {
            "stages_ms": {k: round(v, 2) for k, v in self.timer.ms.items()},
            "loop_fps": round(self.fps, 1), "cpus": os.cpu_count(), "boost": self.boost,
            "worker_boost": st.get("worker_boost", ""),
            "vision_ms": round(st.get("vision_ms", 0.0), 1), "vision_cpu_ms": round(st.get("vision_cpu_ms", 0.0), 1),
            "capture": self.capture.backend, "capture_fps": round(getattr(self.capture, "captured_fps", 0.0), 1),
            "capture_size": "x".join(map(str, getattr(self, "capture_size", ()))),
            "ui_fps": round(self.ui_fps, 1), "ui_draw_ms": round(self.ui_draw_ms, 1),
        }

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        self.capture.start()
        self.actuator.start()
        self.inputs.start()
        self.learner.start()
        if os.environ.get("FSD_LAUNCHER") and not self.dry_run:   # only start.bat can restart us
            self.updater.start()
        if getattr(self.capture, "error", ""):
            self.learner.say(self.capture.error)
        threading.Thread(target=self.control_loop, name="control", daemon=True).start()
        self._t_started = time.perf_counter()
        threading.Thread(target=self._health_later, name="health", daemon=True).start()
        st = self.perception.status()
        ocr = self.perception.ocr.engine.kind if self.perception.ocr else ""
        self.learner.say("Vision: lanes, lights, stop signs, obstacles and your car outline run without AI "
                         "or GPU." + (" YOLO adds extra detail on your GPU." if st.get("device", "").startswith("GPU")
                                      else ""))
        discord().embed("FSD started", "", GREY, [
            ("Vision", st.get("detector", "?"), True), ("Runs on", st.get("device", "?"), True),
            ("Speed reader", ocr or "none", True), ("Params", f"v{self.store.version}", True),
            ("Gemini", "on" if self.learner.gemini.ok else "off", True),
            ("Groq", "on" if self.learner.groq.ok else "off", True),
            ("Mode", "dry run" if self.dry_run else "live", True)])

    def run_health(self) -> None:
        """Plain-words check of everything FSD needs (also on H in the dashboard)."""
        from .health import check
        snap = self.snapshot()
        rep = check(snap.status if snap else {}, snap.world if snap else None, self.fps,
                    time.perf_counter() - self._t_started)
        for line in rep.lines:
            self.learner.say(line)
        discord().embed("Health check: all good" if rep.ok else "Health check: needs attention",
                        "\n".join(rep.lines)[:1800], BLUE if rep.ok else ORANGE)
        if not rep.ok and getattr(self, "reporter", None) is not None:
            self.reporter.report("health check", "\n".join(rep.lines)[:600], auto=True)

    def _health_later(self) -> None:
        for wait in (15.0, 60.0):
            if self._stop.wait(wait if wait == 15.0 else wait - 15.0):
                return
            try:
                self.run_health()
            except Exception as e:  # noqa: BLE001 - a report must never crash FSD
                self.learner.say(f"health check failed: {e}")

    def shutdown(self) -> None:
        discord().embed("FSD closed", "", GREY)
        discord().stop()
        self.updater.stop()
        self.engaged = False
        self.actuator.stop()
        self._stop.set()
        self.capture.stop()
        self.inputs.stop()
        self.learner.stop()
        self.perception.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="ER:LC FSD")
    ap.add_argument("--replay", help="folder/image to use instead of the screen (testing)")
    ap.add_argument("--dry-run", action="store_true", help="never press keys; just show what it would do")
    ap.add_argument("--headless", action="store_true", help="no dashboard window")
    a = ap.parse_args()
    app = App(a.replay, a.dry_run)
    app.start()
    if a.headless:
        try:
            while True:
                time.sleep(1)
                s = app.snapshot()
                if s.world:
                    print(f"{app.fps:4.0f} fps  {s.plan.mode.value:10s} v={s.world.speed_kph:5.1f} "
                          f"lane={s.world.lanes.conf:.2f} light={s.world.signal.state.value}")
        except KeyboardInterrupt:
            app.shutdown()
        return
    from .ui.dashboard import run_dashboard
    try:
        run_dashboard(app)
    except Exception:  # noqa: BLE001
        print("FSD crashed:", log_error("dashboard"))
        app.shutdown()
        sys.exit(3)          # start.bat sees this and restarts the app
    if app.restart_wanted:
        sys.exit(RESTART_CODE)   # start.bat installs the update and starts again


if __name__ == "__main__":
    main()
