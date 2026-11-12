"""Camera rigs for videos and stills rendered from saved states.

Everything here is render-only: it never touches a code path that produces results.

Coordinates are route coordinates (the same as the MuJoCo world): x along the route, y to the robot's left, z up
(z = 0 at outside grade). Every rig returns, per frame, a `CamState`: camera position, look-at point, fovy and an
orthographic flag. `CamState.apply(model)` turns it into a MuJoCo free camera (an `MjvCamera`, built with `aim()` and
`free_camera()` from testbed/render.py) and writes the per-frame lens into the model, so the same CamState drives
both backends of render.py:

    rig = Track(offset=(-3.2, 1.6, 0.7), fovy=40)
    for i in frames:
        replay.set(i)                                   # data holds frame i
        cs = rig(t, subject_from_data(model, data))     # CamState for this frame
        img = backend.render(data, cs.apply(model))     # ClassicBackend or FilamentBackend (render.py)

Lens rules (checked with MuJoCo 3.17 and 4.0):
  * fovy of a free camera is model.vis.global_.fovy, read at every mjv_updateScene. apply() sets it per frame, so
    per-frame fovy works in both backends.
  * orthographic: MuJoCo 3.17 reads model.vis.global_.orthographic, MuJoCo 4.0 reads MjvCamera.orthographic (each
    ignores the other). apply() sets both. In orthographic mode fovy is the vertical extent of the view in metres.
  * render.py's FilamentBackend hands an MjvGLCamera to the Filament wrapper, whose conversion drops the
    orthographic flag. Use `CineFilamentBackend` below (same class, passes the full camera) for orthographic shots in
    Filament, or `Ortho(mode="telephoto")`: a far perspective camera (60 m or more) with a narrow fovy.
"""
from dataclasses import dataclass

import mujoco
import numpy as np

from .render import FilamentBackend, aim, free_camera

MJ4 = int(mujoco.__version__.split(".")[0]) >= 4


# =====================================================================================================================
# Camera state (one frame)
# =====================================================================================================================
_DEFAULT_ZNEAR = {}     # id(model) -> model.vis.map.znear before any near clip was applied


@dataclass
class CamState:
    """One camera for one frame.
    fovy: perspective = vertical field of view in degrees; orthographic = vertical extent of the view in metres.
    near: optional near clip, in metres from the camera (geometry closer than this is cut away; for section views).
    azimuth: used only when the camera looks straight down or up (plan view): the image's up direction in degrees
    (90 = +y up, so x runs to the right)."""
    pos: np.ndarray
    lookat: np.ndarray
    fovy: float = 45.0
    ortho: bool = False
    near: float | None = None
    azimuth: float | None = None

    def __post_init__(self):
        self.pos = np.asarray(self.pos, float)
        self.lookat = np.asarray(self.lookat, float)
        self.fovy = float(self.fovy)

    def angles(self):
        """(distance, azimuth, elevation) of the MuJoCo free camera that sits at pos and looks at lookat."""
        d = self.lookat - self.pos
        dist = float(np.linalg.norm(d))
        if np.hypot(d[0], d[1]) < 1e-7 * max(dist, 1.0):        # straight down or up: azimuth is free
            return dist, 90.0 if self.azimuth is None else float(self.azimuth), -90.0 if d[2] < 0 else 90.0
        return aim(self.pos, self.lookat)

    def mjv(self):
        """The MjvCamera (free camera). Does not set the lens: use apply(model) for rendering."""
        cam = free_camera(self.lookat, *self.angles())
        cam.orthographic = int(self.ortho)
        return cam

    def apply(self, model):
        """Write this frame's lens into `model` (fovy, orthographic, near clip) and return the MjvCamera.
        Call it right before backend.render(data, cam) for every frame (the lens lives in the model)."""
        model.vis.global_.fovy = self.fovy
        model.vis.global_.orthographic = int(self.ortho)     # MuJoCo 3.x reads this one
        z0 = _DEFAULT_ZNEAR.setdefault(id(model), float(model.vis.map.znear))
        if self.near is not None:
            model.vis.map.znear = max(self.near, 1e-3) / model.stat.extent
        else:
            model.vis.map.znear = z0
        return self.mjv()                                     # MuJoCo 4.x reads cam.orthographic

    def basis(self):
        """forward, right, up unit vectors exactly as MuJoCo builds them for this free camera."""
        _, az, el = self.angles()
        ca, sa, ce, se = np.cos(np.radians(az)), np.sin(np.radians(az)), np.cos(np.radians(el)), np.sin(np.radians(el))
        fwd = np.array([ce * ca, ce * sa, se])
        up = np.array([-se * ca, -se * sa, ce])
        return fwd, np.cross(fwd, up), up


def gl_camera(model, data, cs, opt=None, scn=None):
    """The MjvGLCamera that MuJoCo renders with for CamState `cs` (after cs.apply). For checks and projection."""
    cam = cs.apply(model)
    opt = opt or mujoco.MjvOption()
    scn = scn or mujoco.MjvScene(model, 10)
    mujoco.mjv_updateScene(model, data, opt, None, cam, mujoco.mjtCatBit.mjCAT_ALL, scn)
    return mujoco.mjv_averageCamera(scn.camera[0], scn.camera[1])


# =====================================================================================================================
# Filament: pass the full camera (orthographic included)
# =====================================================================================================================
def filament_camera(gl):
    """mjrf.Camera from an MjvGLCamera, keeping the orthographic flag (the wrapper in mujoco.rendering.filament
    drops it)."""
    from mujoco import mjrf
    return mjrf.Camera(pos=gl.pos, forward=gl.forward, up=gl.up, frustum_bottom=gl.frustum_bottom,
                       frustum_top=gl.frustum_top, frustum_near=gl.frustum_near, frustum_far=gl.frustum_far,
                       frustum_center=gl.frustum_center, frustum_width=gl.frustum_width,
                       orthographic=bool(gl.orthographic))


class CineFilamentBackend(FilamentBackend):
    """render.py's FilamentBackend, but the camera goes to Filament with its orthographic flag. Same output
    otherwise (perspective frames are identical)."""
    name = "filament"

    def render(self, data, cam, spheres=None):
        mujoco.mjv_updateScene(self.model, data, self.opt, None, cam, mujoco.mjtCatBit.mjCAT_ALL, self.scn)
        gl = mujoco.mjv_averageCamera(self.scn.camera[0], self.scn.camera[1])
        self.ms.update(data)
        self.r.render([self.frend.View(scene="scn", target="out", camera=filament_camera(gl))])
        return self.px.copy()


def make_cine_backend(name, model, width, height):
    """Like render.make_backend, with the orthographic-aware Filament backend."""
    from .render import ClassicBackend
    return {"classic": ClassicBackend, "filament": CineFilamentBackend}[name](model, width, height)


# =====================================================================================================================
# Subject (what the rigs follow)
# =====================================================================================================================
@dataclass
class Subject:
    pos: np.ndarray          # point to follow (default: pelvis + 0.15 m, as render_states.py)
    yaw: float = 0.0         # heading (rad), 0 = +x


def subject_from_data(model, data, body="pelvis", lift=0.15):
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
    R = data.xmat[bid].reshape(3, 3)
    return Subject(data.xpos[bid] + [0.0, 0.0, lift], float(np.arctan2(R[1, 0], R[0, 0])))


# =====================================================================================================================
# Timing and splines
# =====================================================================================================================
def smootherstep(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * u * (u * (6 * u - 15) + 10)


def ease_warp(u, ramp=0.25):
    """Ease in and out on [0, 1]: speed rises smoothly from 0 over the first `ramp` of the time, stays constant, and
    falls smoothly to 0 over the last `ramp`. ramp = 0.5 gives one smooth S curve; ramp = 0 is linear."""
    u = float(np.clip(u, 0.0, 1.0))
    r = float(np.clip(ramp, 0.0, 0.5))
    if r <= 0:
        return u
    v = 1.0 / (1.0 - r)

    def S(x):                               # integral of smoothstep, S(1) = 0.5
        return x ** 3 - 0.5 * x ** 4
    if u < r:
        return v * r * S(u / r)
    if u > 1 - r:
        return 1.0 - v * r * S((1 - u) / r)
    return v * (u - r / 2)


def _catmull_rom(P, T, t):
    """Catmull-Rom spline through points P (n, d) with knots at times T (Barry-Goldman form). Knots are the key
    times, so the velocity is continuous in time at every key. The ends are extended by reflection."""
    n = len(P)
    if n == 1:
        return P[0].copy()
    k = int(np.clip(np.searchsorted(T, t, side="right") - 1, 0, n - 2))
    i0, i3 = k - 1, k + 2
    p1, p2, t1, t2 = P[k], P[k + 1], T[k], T[k + 1]
    p0, t0 = (P[i0], T[i0]) if i0 >= 0 else (2 * p1 - p2, 2 * t1 - t2)
    p3, t3 = (P[i3], T[i3]) if i3 < n else (2 * p2 - p1, 2 * t2 - t1)
    t = float(np.clip(t, t1, t2))
    A1 = ((t1 - t) * p0 + (t - t0) * p1) / (t1 - t0)
    A2 = ((t2 - t) * p1 + (t - t1) * p2) / (t2 - t1)
    A3 = ((t3 - t) * p2 + (t - t2) * p3) / (t3 - t2)
    B1 = ((t2 - t) * A1 + (t - t0) * A2) / (t2 - t0)
    B2 = ((t3 - t) * A2 + (t - t1) * A3) / (t3 - t1)
    return ((t2 - t) * B1 + (t - t1) * B2) / (t2 - t1)


@dataclass
class Key:
    t: float                 # time (s)
    pos: tuple               # camera position
    lookat: tuple            # look-at point
    fovy: float = 45.0       # deg (or m for orthographic paths)


class Rig:
    """Base class. Call rig(t, subject) once per frame, in time order. Going back in time resets the smoothing."""

    def __call__(self, t, subject=None):
        raise NotImplementedError

    def reset(self):
        pass


class KeyframePath(Rig):
    """Camera path through keyframes: Catmull-Rom splines for position, look-at and fovy.
    ease: "inout" (smooth start and stop over `ramp` of the time; interior keys are passed in order, slightly shifted
    in time), "each" (comes to rest at every key, every key is hit at its time), "linear" (every key at its time,
    no easing at the ends)."""

    def __init__(self, keys, ease="inout", ramp=0.25, ortho=False, near=None):
        keys = sorted(keys, key=lambda k: k.t)
        if len(keys) < 1:
            raise ValueError("need at least one key")
        self.keys = keys
        self.T = np.array([k.t for k in keys], float)
        self.P = np.array([[*k.pos, *k.lookat, k.fovy] for k in keys], float)
        self.ease, self.ramp, self.ortho, self.near = ease, ramp, ortho, near

    def warp(self, t):
        T = self.T
        if len(T) == 1 or t <= T[0]:
            return T[0]
        if t >= T[-1]:
            return T[-1]
        if self.ease == "inout":
            return T[0] + (T[-1] - T[0]) * ease_warp((t - T[0]) / (T[-1] - T[0]), self.ramp)
        if self.ease == "each":
            k = int(np.searchsorted(T, t, side="right") - 1)
            return T[k] + (T[k + 1] - T[k]) * smootherstep((t - T[k]) / (T[k + 1] - T[k]))
        return t

    def at(self, t):
        v = _catmull_rom(self.P, self.T, self.warp(t))
        return CamState(v[:3], v[3:6], max(float(v[6]), 1e-3), self.ortho, self.near)

    def __call__(self, t, subject=None):
        return self.at(t)


# =====================================================================================================================
# Smoothing
# =====================================================================================================================
class _Smooth:
    """Critically damped smoothing (two exponential stages, time constant tau in s), driven by the frame time."""

    def __init__(self, tau):
        self.tau = float(tau)
        self.a = self.b = self.t = None

    def __call__(self, t, x):
        x = np.asarray(x, float)
        if self.a is None or self.tau <= 0 or t < self.t:
            self.a, self.b, self.t = x.copy(), x.copy(), t
            return x.copy()
        k = 1.0 - np.exp(-(t - self.t) / (self.tau / 2))
        self.t = t
        self.a = self.a + k * (x - self.a)
        self.b = self.b + k * (self.a - self.b)
        return self.b.copy()

    def reset(self):
        self.a = self.b = self.t = None


class _SmoothAngle(_Smooth):
    """Same for an angle (rad): unwraps before smoothing."""

    def __call__(self, t, ang):
        if self.a is None or self.tau <= 0 or t < self.t:
            self._u = float(ang)
        else:
            self._u += (float(ang) - self._u + np.pi) % (2 * np.pi) - np.pi
        return float(super().__call__(t, self._u))


def _rz(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _need(subject, rig):
    if subject is None:
        raise ValueError(f"{type(rig).__name__} follows the robot: pass subject=subject_from_data(model, data)")
    return subject


# =====================================================================================================================
# Rigs
# =====================================================================================================================
class Static(Rig):
    """Fixed camera. lookat=None pans to follow the subject (a tripod), smoothed with tau."""

    def __init__(self, pos, lookat=None, fovy=40.0, look_offset=(0, 0, 0), tau=0.6, near=None):
        self.pos, self.lookat, self.fovy, self.near = np.asarray(pos, float), lookat, fovy, near
        self.look_offset = np.asarray(look_offset, float)
        self.s = _Smooth(tau)

    def reset(self):
        self.s.reset()

    def __call__(self, t, subject=None):
        if self.lookat is not None:
            return CamState(self.pos, self.lookat, self.fovy, near=self.near)
        look = self.s(t, _need(subject, self).pos + self.look_offset)
        return CamState(self.pos, look, self.fovy, near=self.near)


class Track(Rig):
    """Follows the robot with a camera offset given in the robot's heading frame (x forward, y left, z up).
    heading="robot" turns with the robot's smoothed yaw; a number fixes the frame's heading (rad, 0 = route
    direction), which avoids the small yaw sway of walking. look: look-at offset in the same frame."""

    def __init__(self, offset=(-3.2, 1.6, 0.7), look=(0.4, 0.0, 0.0), fovy=40.0, tau=0.6, tau_yaw=1.5,
                 heading="robot", near=None):
        self.offset, self.look = np.asarray(offset, float), np.asarray(look, float)
        self.fovy, self.heading, self.near = fovy, heading, near
        self.sp, self.sy = _Smooth(tau), _SmoothAngle(tau_yaw)

    def reset(self):
        self.sp.reset()
        self.sy.reset()

    def __call__(self, t, subject=None):
        s = _need(subject, self)
        p = self.sp(t, s.pos)
        yaw = self.sy(t, s.yaw) if self.heading == "robot" else float(self.heading)
        R = _rz(yaw)
        return CamState(p + R @ self.offset, p + R @ self.look, self.fovy, near=self.near)


class Orbit(Rig):
    """Circles a centre point (the smoothed subject, or a fixed `center`). az: (start, end) in degrees in the route
    frame (0 = camera in front of the robot on the +x side, 90 = robot's left, 180 = behind, 270 = right), moved
    between times t = (t0, t1) with ease-in-out. height: camera height above the centre point; look_z: look-at
    height above it."""

    def __init__(self, radius=3.5, height=0.5, az=(200.0, 340.0), t=(0.0, 8.0), center=None, look_z=0.0,
                 fovy=38.0, ramp=0.5, tau=0.6):
        self.radius, self.height, self.az, self.t = radius, height, az, t
        self.center = None if center is None else np.asarray(center, float)
        self.look_z, self.fovy, self.ramp = look_z, fovy, ramp
        self.s = _Smooth(tau)

    def reset(self):
        self.s.reset()

    def angle(self, t):
        t0, t1 = self.t
        u = ease_warp((t - t0) / (t1 - t0), self.ramp) if t1 > t0 else 1.0
        return np.radians(self.az[0] + u * (self.az[1] - self.az[0]))

    def __call__(self, t, subject=None):
        c = self.center if self.center is not None else self.s(t, _need(subject, self).pos)
        a = self.angle(t)
        pos = c + [self.radius * np.cos(a), self.radius * np.sin(a), self.height]
        return CamState(pos, c + [0, 0, self.look_z], self.fovy)


class Dolly(Rig):
    """Camera on a straight rail parallel to the route (fixed y and z); its x follows the smoothed robot x plus
    `lead`, kept inside x_range. It looks at the smoothed subject plus `look` (route frame).
    follow_z: raise and lower the rail with the robot (ramps and stairs) instead of a fixed z."""

    def __init__(self, y=-4.0, z=1.4, lead=0.0, x_range=(-np.inf, np.inf), look=(0.0, 0.0, 0.0), fovy=35.0,
                 tau=0.8, follow_z=False):
        self.y, self.z, self.lead, self.x_range = y, z, lead, x_range
        self.look, self.fovy, self.follow_z = np.asarray(look, float), fovy, follow_z
        self.s = _Smooth(tau)
        self.z_ref = self.t_last = None

    def reset(self):
        self.s.reset()
        self.z_ref = self.t_last = None

    def __call__(self, t, subject=None):
        p = self.s(t, _need(subject, self).pos)
        if self.z_ref is None or t < self.t_last:          # first frame (or a new pass): the rail starts here
            self.z_ref = p[2]
        self.t_last = t
        x = float(np.clip(p[0] + self.lead, *self.x_range))
        z = self.z + (p[2] - self.z_ref if self.follow_z else 0.0)
        return CamState([x, self.y, z], p + self.look, self.fovy)


class Crane(Rig):
    """Rising or falling camera: moves from `start` to `end` between times t = (t0, t1) with ease-in-out,
    looking at a fixed `lookat` or (None) the smoothed subject plus look_offset. fovy may be a pair (start, end).
    relative=True: start and end are offsets from the smoothed subject (a rising track)."""

    def __init__(self, start, end, t=(0.0, 6.0), lookat=None, look_offset=(0, 0, 0), fovy=40.0, ramp=0.5,
                 relative=False, tau=0.6):
        self.start, self.end = np.asarray(start, float), np.asarray(end, float)
        self.t, self.lookat, self.look_offset = t, lookat, np.asarray(look_offset, float)
        self.fovy = (fovy, fovy) if np.isscalar(fovy) else tuple(fovy)
        self.ramp, self.relative = ramp, relative
        self.s = _Smooth(tau)

    def reset(self):
        self.s.reset()

    def __call__(self, t, subject=None):
        t0, t1 = self.t
        u = ease_warp((t - t0) / (t1 - t0), self.ramp) if t1 > t0 else 1.0
        need = self.lookat is None or self.relative
        p = self.s(t, _need(subject, self).pos) if need else None
        pos = self.start + u * (self.end - self.start)
        if self.relative:
            pos = p + pos
        look = np.asarray(self.lookat, float) if self.lookat is not None else p + self.look_offset
        return CamState(pos, look, self.fovy[0] + u * (self.fovy[1] - self.fovy[0]))


class Drone(Rig):
    """Spline path through keyframes (KeyframePath) plus a very small smooth drift (a few slow sines with random
    phases), like a hovering drone. drift: about the largest offset in m; the look-at point drifts look_drift
    times as much."""

    def __init__(self, keys, drift=0.06, periods=(7.3, 11.9, 17.1), seed=0, ease="inout", ramp=0.25,
                 look_drift=0.3):
        self.path = KeyframePath(keys, ease=ease, ramp=ramp)
        rng = np.random.default_rng(seed)
        self.phase = rng.uniform(0, 2 * np.pi, size=(2, 3, len(periods)))
        self.w = 2 * np.pi / np.asarray(periods, float)
        self.amp = drift / np.sqrt(len(periods))
        self.look_drift = look_drift

    def offset(self, t, k):
        return self.amp * np.sin(self.w[None, :] * t + self.phase[k]).sum(axis=1)

    def __call__(self, t, subject=None):
        cs = self.path.at(t)
        cs.pos = cs.pos + self.offset(t, 0)
        cs.lookat = cs.lookat + self.look_drift * self.offset(t, 1)
        return cs


class Ortho(Rig):
    """Orthographic elevation (side section) or plan (top) view.
    view: "elevation" (camera on the side `side` = -1 (y < 0, x runs left to right in the image) or +1) or "plan"
    (from above, x to the right and y up). center: the middle of the view. height: vertical extent in m (or give
    width and aspect). distance: camera distance from the centre (keep 60 m or more). clip: keep only geometry
    closer than `clip` m in front of the centre plane (a true section cut; None = no cut).
    mode="ortho": a real orthographic camera (classic backend, or CineFilamentBackend in Filament).
    mode="telephoto": a far perspective camera with a narrow fovy that frames the same extent (works in every
    backend, including render.py's FilamentBackend; heights at the centre plane read true, nearer and farther
    things scale by distance / (distance -+ depth)).
    track_x: follow the smoothed subject x (a moving section or plan view)."""

    def __init__(self, view="elevation", center=(24.0, 0.0, 1.5), height=4.0, width=None, aspect=16 / 9, side=-1,
                 distance=60.0, clip=None, mode="ortho", track_x=False, tau=0.8):
        if view not in ("elevation", "plan"):
            raise ValueError("view must be 'elevation' or 'plan'")
        if mode not in ("ortho", "telephoto"):
            raise ValueError("mode must be 'ortho' or 'telephoto'")
        self.view, self.center = view, np.asarray(center, float)
        self.height = float(width / aspect) if width is not None else float(height)
        self.side, self.distance, self.clip, self.mode, self.track_x = side, float(distance), clip, mode, track_x
        self.s = _Smooth(tau)

    def reset(self):
        self.s.reset()

    def __call__(self, t, subject=None):
        c = self.center.copy()
        if self.track_x:
            c[0] = self.s(t, _need(subject, self).pos)[0]
        d = self.distance
        pos = c + ([0, self.side * d, 0] if self.view == "elevation" else [0, 0, d])
        near = None if self.clip is None else max(d - self.clip, 0.05)
        if self.mode == "ortho":
            return CamState(pos, c, self.height, ortho=True, near=near, azimuth=90.0)
        fovy = float(np.degrees(2 * np.arctan(self.height / 2 / d)))
        return CamState(pos, c, fovy, ortho=False, near=near, azimuth=90.0)
