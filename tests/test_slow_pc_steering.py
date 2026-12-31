"""A straight lane must be easy, also on a PC where FSD only sees the road 4-5 times a second.
(30 Dec 2026: FSD answered 0.8 m off-centre with full lock and swung off a straight road.)"""
import math
from collections import deque

import numpy as np
import pytest

from fsd.drive.driver import Driver
from fsd.fast.parallel import advance_lanes
from fsd.gamepad import _approach
from fsd.params import defaults
from fsd.perception.calibrate import from_lines
from fsd.perception.geometry import Geometry
from fsd.settings import Calibration
from fsd.sim.vehicle import Vehicle
from fsd.world import LaneLine, Lanes, Mode, Plan, World


def drive(fps, lag, strength=1.0, offset=0.78, seconds=20.0, seed=0):
    """Straight road, real delays: old pictures, slow game response, chase camera that swings late."""
    rng, p, d, car = np.random.default_rng(seed), dict(defaults()), Driver(), Vehicle()
    car.spec.max_steer_deg *= strength
    lat, psi, cam, t, nxt, last, h = -offset, math.radians(-1), math.radians(-1), 0.0, 0.0, 0.0, 1 / 120
    obs = type("Obs", (), {"s": 0.0, "rise": 3.9, "ret": 6.0})()
    hist, pipe, act, yaw_hint, log = deque(maxlen=200), deque(), (0.0, 0.0), 0.0, []
    while t < seconds:
        hist.append((t, lat, psi, cam, car.state.v))
        if t >= nxt:
            dt = t - last if last else 1 / fps
            last, nxt = t, t + (1 + rng.uniform(-0.35, 0.35)) / fps
            ot, ol, op, oc, _ = min(hist, key=lambda q: abs(q[0] - (t - lag)))
            b, c = -oc + rng.normal(0, 0.01), -ol + (oc - op) * 3.7 + rng.normal(0, 0.05)
            seen = Lanes(center=(0.0, b, c), conf=0.45, width_m=4.2, offset=c, heading=math.atan(b), x_max=40,
                         left=LaneLine((0.0, b, c - 2.1), 40), right=LaneLine((0.0, b, c + 2.1), 40))
            w = World(t=t)
            w.speed_kph = round(min(hist, key=lambda q: abs(q[0] - (t - 0.15)))[4] * 3.6)
            w.speed_valid, w.lanes_t = True, ot
            w.lanes = advance_lanes(seen, car.state.v * (t - ot), yaw_hint * (t - ot))
            d.loop_fps = fps
            d.sense(w, p, t, obs.s, lanes_key=ot, observer=obs)
            yaw_hint = w.yaw_rate
            _, b, c = w.lanes.center
            plan = Plan(mode=Mode.CRUISE, target_speed_kph=25, path=[(x, b * x + c) for x in range(41)])
            cmd = d.act(w, plan, p, dt, t)
            pipe.append((t + 0.15, cmd))
            log.append((t, lat, cmd[0]))
        while pipe and pipe[0][0] <= t:
            act = pipe.popleft()[1]
        s, g = act
        st = car.state
        obs.s = _approach(obs.s, s, 3.9, 6.0, h)
        st.steer = obs.s * car.max_steer()
        st.v = max(0.0, st.v + (max(0, g) * 5.2 * (1 - st.v / 52) - max(0, -g) * 9 - (0.25 if st.v > 0.05 else 0)) * h)
        psi += st.v * math.tan(st.steer) / car.spec.wheelbase * h
        cam += (psi - cam) / 0.35 * h
        lat += st.v * math.sin(psi) * h
        t += h
    return np.array(log)


@pytest.mark.parametrize("fps,lag,strength", [(5, 0.25, 1.0), (5, 0.35, 1.5), (4, 0.4, 1.4), (5, 0.25, 0.6), (20, 0.12, 1.0)])
def test_straight_lane_on_a_slow_pc(fps, lag, strength):
    for seed in range(2):
        log = drive(fps, lag, strength, seed=seed)
        assert np.abs(log[:, 2]).max() < 0.5, "lane keeping must never use full lock"
        assert np.abs(log[:, 1]).max() < 1.0, "swung wide"
        assert np.abs(log[log[:, 0] > 8, 1]).max() < 0.45, "never settled in the lane"


def test_calibration_never_moves_the_car_off_centre():
    W, H = 960, 514
    # a lane whose middle is well left of the car, seen from a car pointing slightly right
    left, right = np.array([-0.55, 520.0]), np.array([0.75, 330.0])
    fields, msg = from_lines(left, right, W, H, Calibration(), car_rear_row=0.66)
    assert fields, msg
    skewed = Calibration()
    skewed.src_quad = [[0.448, 0.519], [0.527, 0.519], [0.5, 0.347], [0.475, 0.347]]      # saved on the user's PC
    fresh = Calibration()
    for k, v in fields.items():
        setattr(fresh, k, v)
    for cal in (fresh, skewed, Calibration()):
        g = Geometry.build(cal, W, H)
        rows = np.linspace(g.horizon_y + 25, H * 0.95, 6)
        lateral = g.screen_to_vehicle(np.stack([np.full(6, W / 2), rows], 1))[:, 1]
        assert np.abs(lateral).max() < 0.03
