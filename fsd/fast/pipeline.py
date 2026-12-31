"""FastPerception: the 60 fps, GPU-free perception pipeline.

Per frame (work picture ~960 px wide):
    paint -> lane lines (screen)      fast/paint.py, fast/screen_lanes.py
    stop bars / crosswalks            fast/screen_lanes.py
    your car's exact outline          perception/ego_shape.py (no AI)
    obstacles in your lane            fast/obstacles.py (no AI)
    traffic lights from lit lamps     fast/lamps.py (no AI, every 2nd frame, sharper picture)
    stop signs (red octagons)         perception/signs.py (no AI, every 3rd frame)
    yaw rate, emergency lights        perception/tracking.py
    speed + speed limits              perception/ocr.py (own thread)
    YOLO (optional extra)             perception/detector.py (own thread, never waited for)
    self-calibration                  fast/autocal.py

Same interface as the old Perception, so planner, recorder, replays and the
dashboard all work unchanged.
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from ..perception.detector import AsyncDetector, Detector
from ..perception.ego_shape import EgoShape
from ..perception.geometry import Geometry
from ..perception.lights import SignalTracker
from ..perception.ocr import OcrWorker
from ..perception.signs import STOP_SIGN_H_M, find_speed_sign_crops, find_stop_signs, sign_plausible, sign_position
from ..perception.tracking import EgoMotion, EmergencyDetector, Tracker, iou
from ..settings import Settings
from ..perception.exposure import AutoExposure, road_roi
from ..perception.visual_odometry import VisualOdometry, hidden_from_box
from ..world import Obj, World
from .autocal import AutoCalibrator
from .lamps import find_lamps
from ..perception.road_model import RoadModel
from .obstacles import ObstacleFinder
from .screen_lanes import ScreenLaneFinder, ScreenLaneResult

ROOT = Path(__file__).resolve().parents[2]


class Rate:
    """Counts how many times a second something happens."""

    def __init__(self):
        self.n = 0
        self.t0 = time.perf_counter()
        self.value = 0.0

    def tick(self) -> None:
        self.n += 1
        now = time.perf_counter()
        if now - self.t0 >= 1.0:
            self.value = self.n / (now - self.t0)
            self.n, self.t0 = 0, now


class Background:
    """Runs a slow job on the newest frame in its own thread; the main loop only
    ever reads the last finished result, so it never waits."""

    def __init__(self, fn, name: str, min_period: float = 0.0):
        import threading
        self.fn = fn
        self.min_period = min_period
        self.result = None
        self.ms = 0.0
        self.rate = Rate()
        self._args = None
        self._lock = threading.Lock()
        self._new = threading.Event()
        self._stop = threading.Event()
        threading.Thread(target=self._run, name=name, daemon=True).start()

    def submit(self, *args) -> None:
        with self._lock:
            self._args = args
        self._new.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            self._new.wait(0.5)
            self._new.clear()
            with self._lock:
                args, self._args = self._args, None
            if args is None:
                continue
            t0 = time.perf_counter()
            try:
                self.result = self.fn(*args)
            except Exception:  # noqa: BLE001 - a bad frame must never kill the worker
                pass
            dt = time.perf_counter() - t0
            self.ms = 0.8 * self.ms + 0.2 * dt * 1000
            self.rate.tick()
            if self.min_period > dt:
                time.sleep(self.min_period - dt)

    def stop(self) -> None:
        self._stop.set()
        self._new.set()


class FastPerception:
    def __init__(self, settings: Settings, use_detector: bool = True, use_ocr: bool = True,
                 on_calibrated=None, live: bool | None = None):
        self.s = settings
        self.cal = settings.calibration
        self.on_calibrated = on_calibrated
        self.live = use_ocr if live is None else live
        self.geo: Geometry | None = None
        self.screen: ScreenLaneFinder | None = None
        self.signals: SignalTracker | None = None
        self.motion: EgoMotion | None = None
        self.tracker = Tracker()
        self.emerg = EmergencyDetector()
        self.obstacles = ObstacleFinder()
        self.road_model = RoadModel()
        self.yaw_hint: float | None = None          # set by the driving core (not used for shifting here)
        self.vo = VisualOdometry()                  # speed + turn rate from the road moving under us
        self.exposure = AutoExposure()              # night / dusk: brighten for the lane finders
        self.ego_shape = EgoShape()
        self.ego_box: tuple[int, int, int, int] = (0, 0, 0, 0)
        self.autocal = AutoCalibrator(self.cal)
        from .autocal import Bootstrap
        self.bootstrap = Bootstrap(self.cal)
        self.detector = None
        if use_detector:
            try:
                self.detector = Detector(ROOT, settings.model_path, settings.fallback_model, settings.device)
            except Exception:  # noqa: BLE001 - YOLO is optional
                self.detector = None
        self.async_det = AsyncDetector(self.detector) if (self.live and self.detector and self.detector.ok) else None
        self._det_seq = 0
        self._yolo_objs: list[Obj] = []
        self.ocr = OcrWorker(self.cal, on_calibrated).start() if use_ocr else None
        self.frame_id = 0
        self.rate = Rate()
        self.ms = 0.0
        self._lamps: list[Obj] = []
        self._stops: list[Obj] = []
        self._last_sign_submit = 0.0
        self.last_objects: list[Obj] = []
        self.last_screen: ScreenLaneResult | None = None
        self.messages: list[str] = []
        self._bg_ego = Background(self._ego_job, "ego-outline", 0.4) if self.live else None
        self._bg_objs = Background(self._objects_job, "lamps-signs", 0.08) if self.live else None

    # ------------------------------------------------------------------ setup
    def _setup(self, W: int, H: int) -> None:
        self.geo = Geometry.build(self.cal, W, H)
        self.screen = ScreenLaneFinder(self.geo)
        self.signals = SignalTracker(self.geo, self.cal.cam_to_bumper_m)
        self.motion = EgoMotion(self.geo.focal_px)
        self.ego_box = self.cal.ego_px(W, H)
        self.ego_home = self.ego_box            # where the car normally sits; the outline may not wander off
        from ..perception.ego_shape import EgoHome
        self.home = EgoHome(self.ego_home, W, H)
        self.ego_shape = EgoShape()
        # after a window size change, everything remembered in the old picture's pixels is void
        self.obstacles = ObstacleFinder()
        self.road_model = RoadModel()
        self.vo = VisualOdometry()
        self.exposure = AutoExposure()
        self.autocal = AutoCalibrator(self.cal)
        from .autocal import Bootstrap
        self.bootstrap = Bootstrap(self.cal)
        self._cal_trial = None

    def _self_calibrate(self, res, W: int, H: int, rear, t: float):
        """Camera self-calibration with two safety rules:
          * while the lanes are seen well, the calibration is left alone (an automatic 'fine-tune'
            on a working camera once moved the horizon and lost the right line: 0.91 -> 0.44)
          * every change is on trial: if the lanes are seen worse 2 s later, it's undone and
            self-calibration rests for a minute.
        Returns (fields to apply or None, message)."""
        from collections import deque
        hist = self.__dict__.setdefault("_conf_hist", deque(maxlen=240))
        hist.append((t, float(res.lanes.conf)))

        def mean(a, b):
            v = [c for tt, c in hist if a <= tt <= b]
            return sum(v) / len(v) if v else 0.0
        trial = getattr(self, "_cal_trial", None)
        if trial is not None:
            t0, old, before = trial
            if t - t0 >= 2.0:
                self._cal_trial = None
                after = mean(t0 + 0.6, t)
                if after < before - 0.12:
                    self.autocal.last_apply = t + 60.0
                    self.bootstrap.last_apply = t + 60.0
                    return dict(old), (f"Undid the automatic camera change - lanes were seen worse with it "
                                       f"({before:.2f} -> {after:.2f}).")
            return None, ""
        recent = mean(t - 2.0, t)
        fields, msg = None, ""
        if recent < 0.6:                          # only when the lanes are NOT already seen well
            fields = self.autocal.add(res.ego_pair_screen, W, H, rear, t)
            msg = self.autocal.message
        else:
            self.autocal.add(None, W, H, rear, t)
        if not fields and res.masks is not None:
            fields = self.bootstrap.add(res.masks.paint | res.masks.yellow, self.ego_box, self.geo.horizon_y,
                                        W, H, res.lanes.conf, rear, t)
            msg = self.bootstrap.message
        if fields:
            old = {k: (list(map(list, v)) if k == "src_quad" else (list(v) if isinstance(v, (list, tuple)) else v))
                   for k, v in ((k, getattr(self.cal, k)) for k in fields)}
            self._cal_trial = (t, old, recent)
        return fields, msg

    def _rebuild_geometry(self, W: int, H: int) -> None:
        """New calibration: keep trackers/ego, rebuild everything geometric."""
        self.geo = Geometry.build(self.cal, W, H)
        if getattr(self, "home", None) is not None and not self.home.moved:
            # the car box comes with the calibration (re-expressed for this window shape)
            from ..perception.ego_shape import EgoHome
            self.ego_home = self.ego_box = self.cal.ego_px(W, H)
            self.home = EgoHome(self.ego_home, W, H)
        self.screen.set_geometry(self.geo)
        self.signals = SignalTracker(self.geo, self.cal.cam_to_bumper_m)
        self.motion = EgoMotion(self.geo.focal_px)

    # back-compat for code that used the old Perception attributes
    @property
    def lanes(self):
        return self.screen

    def status(self) -> dict:
        d = self.detector
        dev = ""
        if d is not None and d.ok:
            dev = f"GPU {d.gpu_name}" if d.gpu_name else "CPU"
        return {
            "detector": ("custom ER:LC model" if d and d.custom else "COCO model" if d and d.ok else "no-AI vision"),
            "device": dev,
            "det_ms": self.async_det.ms if self.async_det else 0.0,
            "det_fps": self.async_det.fps if self.async_det else 0.0,
            "vision_fps": self.rate.value,
            "lights_fps": self._bg_objs.rate.value if self._bg_objs else 0.0,
            "vision_ms": self.ms,
            "ocr": self.ocr.status if self.ocr else "off",
            "autocal": self.autocal.message,
        }

    # ------------------------------------------------------------------ background jobs
    def _ego_job(self, frame, box, t):
        self.ego_shape.update(frame, box, t)
        return True

    def _objects_job(self, frame, fine, horizon_y):
        H, W = frame.shape[:2]
        src = fine if fine is not None else frame
        k = W / src.shape[1]
        lamps = find_lamps(src, horizon_y / k, scale_to=k)
        stops = find_stop_signs(frame, horizon_y, fine=fine)
        return lamps, stops

    # ------------------------------------------------------------------ ego car
    def _update_ego(self, frame: np.ndarray, t: float) -> np.ndarray:
        """Exact outline of our car (no AI); the ego box follows it. Returns a mask for paint finding."""
        if self._bg_ego is not None:
            self._bg_ego.submit(frame, self.ego_box, t)
        else:
            self.ego_shape.update(frame, self.ego_box, t)
        H, W = frame.shape[:2]
        bb = self.ego_shape.bbox
        if bb is not None:
            x1, y1, x2, y2 = bb
            cx, cy, bw, bh = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
            # the outline may follow the car but never balloon over the road (EgoHome: near the usual
            # spot and size - and the usual spot itself follows the camera zoom)
            sane = self.home.judge(bb)
            self.ego_home = self.home.box
            if sane:
                m = 0.06
                target = (x1 - m * bw, y1 - m * bh, x2 + m * bw, y2 + m * bh)
                self.ego_box = tuple(int(0.7 * e + 0.3 * tv) for e, tv in zip(self.ego_box, target))
            else:
                self.ego_shape.reset()
                self.ego_box = self.ego_home
        mask = np.zeros((H, W), np.uint8)
        if self.ego_shape.mask is not None:
            self.ego_shape.paste(mask, 1.0, 1.0)
            # hard limit: nothing outside a box around the car's usual spot. Sideways and down the
            # car can swing a bit on bends; UP is where the car in front of us shows - with a fixed
            # camera our roof never rises much, so a car parked just ahead can't be swallowed.
            hx1, hy1, hx2, hy2 = self.ego_home
            mw, mh = int(0.3 * (hx2 - hx1)), int(0.3 * (hy2 - hy1))
            mt = int(0.08 * (hy2 - hy1))
            lim = np.zeros_like(mask)
            lim[max(0, hy1 - mt):hy2 + mh, max(0, hx1 - mw):hx2 + mw] = 255
            mask &= lim
            # the core of the usual car spot is always our car, whatever the outline says
            # (dark roofs/windows can fool GrabCut and then a "lane line" shows up on our roof)
            cw, ch = int(0.12 * (hx2 - hx1)), int(0.10 * (hy2 - hy1))
            mask[max(0, hy1 + ch):hy2 - ch, max(0, hx1 + cw):hx2 - cw] = 255
            mask = cv2.dilate(mask, np.ones((7, 7), np.uint8))
        else:
            mask = box_mask(self.ego_box, H, W)
        return mask

    def _is_ego(self, box) -> bool:
        ex1, ey1, ex2, ey2 = self.ego_box
        ew, eh = ex2 - ex1, ey2 - ey1
        x1, y1, x2, y2 = box
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        inside = (ex1 - 0.25 * ew < cx < ex2 + 0.25 * ew) and (ey1 - 0.25 * eh < cy < ey2 + 0.25 * eh)
        return bool(inside or iou(box, self.ego_box) > 0.3)

    # ------------------------------------------------------------------ main
    def process(self, frame: np.ndarray, p: dict, t: float | None = None, fine: np.ndarray | None = None) -> World:
        t = time.perf_counter() if t is None else t
        t_start = time.perf_counter()
        H, W = frame.shape[:2]
        if self.geo is None or self.geo.W != W or self.geo.H != H:
            self._setup(W, H)
        geo = self.geo
        w = World(t=t, frame_id=self.frame_id)
        self.frame_id += 1
        tm = {}

        # ---- your car ----
        t0 = time.perf_counter()
        ego_mask = self._update_ego(frame, t)
        tm["ego"] = time.perf_counter() - t0

        # ---- lanes, stop bars, crosswalks ----
        t0 = time.perf_counter()
        lit = self._brighten(frame, W, H)
        res = self.screen.process(lit, ego_mask, p["lane_smoothing"], p["lane_width_m"], t)
        self.last_screen = res
        w.lanes = res.lanes
        w.lanes_t = t
        w.road_edges = self._edges(lit, res, ego_mask)
        tm["road"] = time.perf_counter() - t0
        w.stop_line_dist = res.stop_line if res.stop_line is not None else 999.0
        w.crosswalk_dist = res.crosswalk if res.crosswalk is not None else 999.0
        tm["lanes"] = time.perf_counter() - t0

        # ---- self-calibration ----
        rear = (self.ego_shape.bbox[3] / H) if self.ego_shape.bbox else None
        fields, msg = self._self_calibrate(res, W, H, rear, t)
        if fields:
            for k, v in fields.items():
                setattr(self.cal, k, v)
            self._rebuild_geometry(W, H)
            self.messages.append(msg)
            if self.on_calibrated:
                try:
                    self.on_calibrated()
                except Exception:  # noqa: BLE001
                    pass

        # ---- objects ----
        t0 = time.perf_counter()
        objs: list[Obj] = []
        # traffic lights from lamps + stop signs: background thread (~20x/s), sharper picture
        if self._bg_objs is not None:
            self._bg_objs.submit(frame, fine, geo.horizon_y)
            if self._bg_objs.result is not None:
                self._lamps, self._stops = self._bg_objs.result
        else:
            self._lamps, self._stops = self._objects_job(frame, fine, geo.horizon_y)
        objs += [Obj(o.kind, o.box, o.score, extra=dict(o.extra)) for o in self._lamps]
        objs += [Obj(o.kind, o.box, o.score, extra=dict(o.extra)) for o in self._stops]
        # YOLO, if it's there: never waited for
        min_score = min(p["light_min_score"], p["object_min_score"])
        if self.async_det is not None:
            self.async_det.submit(frame, min_score)
            r_objs, rframe, rt, seq = self.async_det.latest()
            if rframe is not None and rframe.shape == frame.shape and t - rt < 0.8:
                self._yolo_objs = [Obj(o.kind, o.box, o.score, extra=dict(o.extra)) for o in r_objs]
            elif t - rt >= 0.8:
                self._yolo_objs = []
        elif self.detector is not None and self.detector.ok and not self.live:
            self._yolo_objs = self.detector.detect(frame, min_score)
        for o in self._yolo_objs:
            if o.kind == "light" and any(iou(o.box, l.box) > 0.1 for l in objs if l.kind == "light"):
                continue                       # the lamp finder already has this light
            objs.append(Obj(o.kind, o.box, o.score, extra=dict(o.extra)))
        tm["objects"] = time.perf_counter() - t0

        lights, others = [], []
        for ob in objs:
            if ob.kind == "light":
                if ob.score >= p["light_min_score"]:
                    lights.append(ob)
                continue
            if ob.score < p["object_min_score"]:
                continue
            if ob.kind in ("car", "emergency") and self._is_ego(ob.box):
                continue
            if ob.kind in ("car", "person", "cone", "emergency"):
                x1, y1, x2, y2 = ob.box
                gp = geo.ground_point((x1 + x2) / 2, y2)
                if gp is None:
                    continue
                ob.x, ob.y = gp
                if ob.kind == "person":
                    ob.extra["half_width"] = 0.4
                else:
                    c = geo.screen_to_vehicle(np.array([[x1, y2], [x2, y2]], np.float32))
                    ob.extra["half_width"] = float(np.clip(abs(c[1, 1] - c[0, 1]) / 2, 0.3, 2.0))
            elif ob.kind in ("stop_sign", "speed_sign"):
                ob.x, ob.y = sign_position(geo, ob.box, STOP_SIGN_H_M, self.cal.cam_to_bumper_m)
                if ob.kind == "stop_sign" and not sign_plausible(geo, ob.box, ob.x, ob.y, self.cal.cam_to_bumper_m):
                    continue                                  # red leaves / roofs: not on a post by the road
            others.append(ob)

        # obstacles from free space (no AI): skip if YOLO already sees a car at that spot
        t0 = time.perf_counter()
        free = self.obstacles.find(lit, res.lanes, self.screen, res.masks.wide, ego_mask, p["lane_width_m"],
                                   edges=w.road_edges)
        for o in free:
            if not any(c.kind in ("car", "person", "cone") and abs(c.x - o.x) < 4 for c in others):
                others.append(o)
        tm["obstacles"] = time.perf_counter() - t0
        w.clear_ahead_m = self.obstacles.clear_to
        # road hidden behind our own car: at least up to the top of its outline on screen
        w.extra_hidden_m = max(self.obstacles.hidden_to, hidden_from_box(geo, self.ego_box, frame.shape[1]))

        others = self.tracker.update(others, t)
        lane_cy = res.lanes.center[2] if res.lanes.conf > 0 else 0.0
        w.signal = self.signals.update(frame, lights, lane_cy, p["flash_window_s"], t)
        w.objects = others + lights

        for ob in others:
            if ob.kind == "stop_sign" and 0 < ob.x < 70 and -3.0 < ob.y - lane_cy < 9.0:
                w.stop_sign_dist = min(w.stop_sign_dist, ob.x)

        # ---- speed + limits (OCR thread) ----
        if self.ocr is not None:
            crops = []
            src = fine if fine is not None else frame
            if t - self._last_sign_submit > 0.35:
                self._last_sign_submit = t
                k = src.shape[1] / W
                crops = [c for b, c in find_speed_sign_crops(src, geo.horizon_y * k) if (b[0] + b[2]) / 2 > src.shape[1] * 0.5]
            self.ocr.submit(src, crops)
            self.ocr.fast_read(src)                    # every frame once the digits are learned
            w.speed_kph = self.ocr.speed_kph
            w.speed_valid = self.ocr.speed_valid
            w.speed_unit = self.ocr.unit
            if self.ocr.limit_kph is not None:
                w.speed_limit_kph = self.ocr.limit_kph

        # ---- motion, emergency, scene ----
        w.yaw_rate = self.motion.update(frame, geo.horizon_y, t)
        w.vo = self._visual_odometry(frame, geo, t, w)
        w.emergency_near = self.emerg.update(frame, [o for o in others if o.kind in ("car", "emergency")], t) \
            or any(o.kind == "emergency" and o.x < 60 for o in others)
        small = cv2.resize(frame, (64, 36))
        w.tunnel = float(small[18:, :].mean()) < 55
        w.road_conf = res.lanes.conf
        w.horizon_y = geo.horizon_y
        w.vanish_x = self.screen.vp_x
        tm.update({k: v for k, v in res.timings.items()})
        tm["total"] = time.perf_counter() - t_start
        w.timings = tm
        self.ms = 0.9 * self.ms + 0.1 * tm["total"] * 1000
        self.rate.tick()
        self.last_objects = w.objects
        return w

    # ------------------------------------------------------------------ split jobs (parallel engine)
    def lanes_job(self, frame: np.ndarray, p: dict, t: float, ego_mask: np.ndarray | None,
                  ego_rear: float | None) -> dict:
        """Everything that needs the lane result: paint, lanes, stop bars, crosswalks, free-space
        obstacles, self-calibration. Run in a worker process; returns small picklable data."""
        t_start = time.perf_counter()
        H, W = frame.shape[:2]
        if self.geo is None or self.geo.W != W or self.geo.H != H:
            self._setup(W, H)
        if ego_mask is None or ego_mask.shape != (H, W):
            ego_mask = box_mask(self.ego_box, H, W)
        frame = self._brighten(frame, W, H)
        res = self.screen.process(frame, ego_mask, p["lane_smoothing"], p["lane_width_m"], t)
        cal_fields, cal_msg = self._self_calibrate(res, W, H, ego_rear, t)
        if cal_fields:
            for k, v in cal_fields.items():
                setattr(self.cal, k, v)
            self._rebuild_geometry(W, H)
        edges = self._edges(frame, res, ego_mask)
        free = self.obstacles.find(frame, res.lanes, self.screen, res.masks.wide, ego_mask, p["lane_width_m"],
                                   edges=edges)
        paint = None
        if res.masks is not None:
            paint = np.packbits((res.masks.paint | res.masks.wide) > 0, axis=None)
        return {
            "t": t, "lanes": res.lanes, "stop": res.stop_line, "cross": res.crosswalk,
            "chains": [(np.asarray(pts, np.int16), ego, yel) for pts, ego, yel in res.chains_screen],
            "paint": paint, "shape": (H, W), "obstacles": free, "edges": edges,
            "night_gain": self.exposure.gain,
            "clear_to": self.obstacles.clear_to, "hidden_to": self.obstacles.hidden_to,
            "vp_x": self.screen.vp_x, "ego_pair": res.ego_pair_screen,
            "cal": dict(cal_fields) if cal_fields else None, "cal_msg": cal_msg if cal_fields else "",
            "timings": {**{k: v for k, v in res.timings.items()}, "lanes_total": time.perf_counter() - t_start},
        }

    def _brighten(self, frame, W, H):
        """Night / dusk: the lane, road and obstacle finders see a brightened picture."""
        if self.geo is None:
            return frame
        try:
            roi = road_roi(self.geo, hidden_from_box(self.geo, self.ego_box, W), W, H)
            self.exposure.update(frame, roi)
            return self.exposure.apply(frame)
        except Exception:  # noqa: BLE001
            return frame

    def _visual_odometry(self, frame, geo, t, w):
        try:
            hidden = hidden_from_box(geo, self.ego_box, frame.shape[1])
            c = w.lanes.center[2] if w.lanes.conf > 0.4 else 0.0
            prior = w.speed_kph / 3.6 if w.speed_valid else None
            r = self.vo.update(frame, geo, t, hidden, c, v_prior=prior)
            if getattr(self, "home", None) is not None:
                self.home.moving = bool(r is not None and r.ok and r.v > 3.0)
            return r
        except Exception:  # noqa: BLE001 - never break perception
            return None

    def _edges(self, frame, res, ego_mask):
        """Road surface edges (works without lane lines)."""
        try:
            paint = None
            if res.masks is not None:
                paint = (res.masks.paint > 0) | (res.masks.wide > 0)
            heading_y = res.lanes.center[2] if res.lanes.conf > 0.4 else 0.0
            if abs(heading_y) > 2.5:
                heading_y = 0.0
            return self.road_model.update(frame, self.screen, paint, ego_mask, heading_y)
        except Exception:  # noqa: BLE001 - never let the road model break the lanes
            return None

    def objects_job(self, frame: np.ndarray, fine: np.ndarray | None, t: float, do_ego: bool) -> dict:
        """Lamps, stop signs and (now and then) the exact outline of our car. Worker process."""
        H, W = frame.shape[:2]
        if self.geo is None or self.geo.W != W or self.geo.H != H:
            self._setup(W, H)
        t0 = time.perf_counter()
        lamps, stops = self._objects_job(frame, fine, self.geo.horizon_y)
        ego = None
        if do_ego:
            self.ego_shape.update(frame, self.ego_box, t)
            if self.ego_shape.mask is not None:
                ego = (self.ego_shape.region, self.ego_shape.mask.copy(), self.ego_shape.bbox)
        return {"t": t, "lamps": lamps, "stops": stops, "ego": ego, "ms": (time.perf_counter() - t0) * 1000}

    def close(self) -> None:
        if self.ocr:
            self.ocr.stop()
        if self.async_det:
            self.async_det.stop()
        for b in (self._bg_ego, self._bg_objs):
            if b is not None:
                b.stop()


def box_mask(box, H: int, W: int) -> np.ndarray:
    """Mask for our car when only its box is known (no outline yet). Generous below and to the
    sides: with a zoomed-in camera the car pokes out of the box, and its bright rear lights,
    plate and body edge then got linked into the lane line beside it (a phantom line 0.9 m
    from the middle of the car)."""
    x1, y1, x2, y2 = (int(v) for v in box)
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    m = np.zeros((H, W), np.uint8)
    m[max(0, y1 - int(0.03 * bh)):min(H, y2 + int(0.35 * bh)),
      max(0, x1 - int(0.04 * bw)):min(W, x2 + int(0.04 * bw))] = 255
    return m
