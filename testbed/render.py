"""Offscreen rendering (videos / snapshots) and the shared overlay drawing."""
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def follow_camera(model, body="pelvis", distance=3.2, azimuth=135.0, elevation=-15.0):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
    cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
    return cam


def _font(size):
    for name in ("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


class Recorder:
    def __init__(self, sim, width=1280, height=720, fps=25, distance=3.2, azimuth=135.0, elevation=-15.0):
        self.sim = sim
        self.renderer = mujoco.Renderer(sim.model, height=height, width=width)
        self.cam = follow_camera(sim.model, distance=distance, azimuth=azimuth, elevation=elevation)
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[4] = 1          # payload, obstacles and hazards (hidden from RPL's depth cameras)
        self.opt.geomgroup[3] = 1          # realsite decoration (the other courses have none)
        self.fps = fps
        self.font = _font(int(height * 0.026))
        self.font_big = _font(int(height * 0.04))

    def frame(self, title=None):
        sim = self.sim
        self.renderer.update_scene(sim.data, camera=self.cam, scene_option=self.opt)
        if sim.meter is not None:
            sim.meter.draw(self.renderer.scene, sim.data)
        img = Image.fromarray(self.renderer.render())
        draw = ImageDraw.Draw(img, "RGBA")
        lines = sim.status_lines()
        pad = 10
        lh = self.font.size + 6
        w = 430
        draw.rounded_rectangle([pad, pad, pad + w, pad + 12 + lh * len(lines)], 8, fill=(0, 0, 0, 140))
        for i, (k, v) in enumerate(lines):
            y = pad + 6 + i * lh
            draw.text((pad + 10, y), k, font=self.font, fill=(200, 200, 200, 255))
            color = (255, 255, 255, 255)
            if v.startswith("SUCCESS"):
                color = (90, 230, 120, 255)
            elif v.startswith("FAIL") or v.startswith("HIT"):
                color = (255, 90, 80, 255)
            draw.text((pad + 170, y), v, font=self.font, fill=color)
        if title:
            tw = draw.textlength(title, font=self.font_big)
            draw.rounded_rectangle([img.width / 2 - tw / 2 - 14, img.height - 70, img.width / 2 + tw / 2 + 14,
                                    img.height - 18], 10, fill=(0, 0, 0, 150))
            draw.text((img.width / 2 - tw / 2, img.height - 66), title, font=self.font_big, fill=(255, 210, 60, 255))
        return np.asarray(img)

    def close(self):
        self.renderer.close()


# =====================================================================================================================
# Cinematic rendering from saved states (headless runs save states, videos are rendered from them afterwards):
# camera rigs, the overlay, and two backends: MuJoCo's classic renderer (works in the main environment) and
# Filament (better light; needs a separate environment with MuJoCo 4.0).
# =====================================================================================================================
def draw_overlay(img, lines, title=None):
    """HUD panel (top left) and an optional caption (bottom centre) on a PIL image; same look as Recorder."""
    h = img.height
    font, font_big = _font(int(h * 0.026)), _font(int(h * 0.04))
    draw = ImageDraw.Draw(img, "RGBA")
    if lines:
        pad, lh = int(h * 0.014), font.size + 6
        w = int(h * 0.6)
        draw.rounded_rectangle([pad, pad, pad + w, pad + 12 + lh * len(lines)], 8, fill=(0, 0, 0, 140))
        for i, (k, v) in enumerate(lines):
            y = pad + 6 + i * lh
            draw.text((pad + 10, y), k, font=font, fill=(200, 200, 200, 255))
            color = (255, 255, 255, 255)
            if v.startswith("SUCCESS"):
                color = (90, 230, 120, 255)
            elif v.startswith("FAIL") or v.startswith("HIT"):
                color = (255, 90, 80, 255)
            draw.text((pad + int(w * 0.4), y), v, font=font, fill=color)
    if title:
        tw = draw.textlength(title, font=font_big)
        y0 = img.height - int(h * 0.1)
        draw.rounded_rectangle([img.width / 2 - tw / 2 - 14, y0, img.width / 2 + tw / 2 + 14, y0 + font_big.size + 22],
                               10, fill=(0, 0, 0, 150))
        draw.text((img.width / 2 - tw / 2, y0 + 8), title, font=font_big, fill=(255, 210, 60, 255))
    return img


def free_camera(lookat, distance, azimuth, elevation):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance, cam.azimuth, cam.elevation = float(distance), float(azimuth), float(elevation)
    return cam


def aim(pos, target):
    """Free-camera distance, azimuth and elevation for a camera at `pos` looking at `target`."""
    d = np.asarray(target, float) - np.asarray(pos, float)
    dist = float(np.linalg.norm(d))
    return dist, float(np.degrees(np.arctan2(d[1], d[0]))), float(np.degrees(np.arcsin(d[2] / dist)))


class CameraDirector:
    """Chooses and moves the camera from the robot's position, frame by frame.
    mode "track": a smooth chase camera. "cinematic": the course's shot list (fixed site cameras that pan with the
    robot, cut by the robot's progress); courses without a shot list fall back to "track"."""

    def __init__(self, mode="cinematic", shots=None, fps=25, distance=3.6, azimuth=140.0, elevation=-15.0, tau=0.6):
        self.mode = mode if shots else "track"
        self.shots = shots or []
        self.alpha = 1.0 - np.exp(-1.0 / (fps * tau))     # exponential smoothing per frame
        self.track = dict(distance=distance, azimuth=azimuth, elevation=elevation)
        self.look = None
        self.x_max = -np.inf
        self.shot = None

    def camera(self, target, x):
        target = np.asarray(target, float)
        self.x_max = max(self.x_max, x)                 # cut only forward: no flicker at a boundary
        shot = None
        if self.mode == "cinematic":
            shot = next((s for s in self.shots if s.x_from <= self.x_max < s.x_to), None)
        if shot is not self.shot:
            self.look = target.copy()                   # a cut: the new camera starts on the robot
            self.shot = shot
        self.look = target.copy() if self.look is None else self.look + self.alpha * (target - self.look)
        if shot is None or shot.kind == "track":
            p = self.track if shot is None else dict(distance=shot.distance, azimuth=shot.azimuth,
                                                     elevation=shot.elevation)
            return free_camera(self.look, p["distance"], p["azimuth"], p["elevation"])
        return free_camera(self.look, *aim(shot.pos, self.look))

    @property
    def shot_name(self):
        return self.shot.name if self.shot is not None else "track"


class ClassicBackend:
    """MuJoCo's classic OpenGL renderer (works in the main environment)."""
    name = "classic"

    def __init__(self, model, width, height):
        self.model = model
        self.r = mujoco.Renderer(model, height=height, width=width)
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[3] = self.opt.geomgroup[4] = 1

    def render(self, data, cam, spheres=None):
        self.r.update_scene(data, camera=cam, scene_option=self.opt)
        if spheres:
            scn = self.r.scene
            for c, rad, rgba in spheres:
                if scn.ngeom >= scn.maxgeom:
                    break
                mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, [rad, 0, 0], c,
                                    np.eye(3).flatten(), np.array(rgba, np.float32))
                scn.ngeom += 1
        return self.r.render()

    def close(self):
        self.r.close()


# Filament light levels, chosen by rendering a sweep (sun 60k to 100k, sky 10k to 30k, exposure 0 or +1) and
# comparing the stair and corridor frames: these keep the sunlit floor from washing out and the corridor under the
# slab readable. With any positive intensity, Filament treats all lights as physical (candela) and drops
# its default camera headlight, which made the classic-style scene look flat.
FILAMENT_LIGHTS = dict(sun=100000.0, sky=15000.0, work=3000.0, exposure=0.0)


def filament_sky_light(spec):
    """before_compile hook for Filament (render only, never for simulation): physical light levels, the sky picture
    as an image light (soft ambient light from the sky), no classic fill light."""
    if not hasattr(mujoco.mjtLightType, "mjLIGHT_IMAGE"):
        return
    L = FILAMENT_LIGHTS
    for lt in list(spec.lights):
        if lt.name == "sun":
            lt.intensity = L["sun"]
            lt.bulbradius = 0.02
        elif lt.name == "sky_fill":
            lt.active = False
        elif lt.name.startswith("work_"):
            lt.intensity = L["work"]
        elif lt.name in ("main_light", "side_light", "back_light"):      # lights of the simple courses (scene.py)
            lt.intensity = L["sun"] * (0.6 if lt.name == "main_light" else 0.2)
    if spec.texture("sky") is not None:
        sky = spec.worldbody.add_light(name="sky_image")
        sky.type = mujoco.mjtLightType.mjLIGHT_IMAGE
        sky.texture = "sky"
        sky.intensity = L["sky"]
    spec.add_numeric(name="filament.cg.exposure", data=[L["exposure"]])


class FilamentBackend:
    """MuJoCo 4.0's Filament renderer, offscreen with the OpenGL backend. Needs a separate environment with
    MuJoCo 4.0."""
    name = "filament"

    def __init__(self, model, width, height):
        import collections.abc as abc
        if not hasattr(abc, "Buffer"):          # the helper imports collections.abc.Buffer (Python 3.12+)
            abc.Buffer = type("Buffer", (), {})
        from mujoco import mjrf
        import mujoco.studio.window  # noqa: F401  registers the filament: material files
        from mujoco.rendering.filament import model_scene
        from mujoco.rendering.filament import renderer as frend
        self.mjrf, self.frend = mjrf, frend
        self.model = model
        cfg = mjrf.ContextConfig()
        cfg.graphics_api = mjrf.GraphicsApi.GRAPHICS_API_OPENGL
        self.ctx = mjrf.Context(cfg)
        self.r = frend.Renderer(self.ctx)
        self.ms = model_scene.ModelScene(self.ctx, model, self.r.scene("scn"))
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[3] = self.opt.geomgroup[4] = 1
        self.ms._renderables.set_options(self.opt)
        # MuJoCo 4.0 draws the model's skybox by itself; uploading it again here breaks Filament ("Invalid texture
        # still bound to MaterialInstance: 'Skybox'"). _skybox_texture() stays for models where it is missing.
        self.px = np.zeros((height, width, 3), np.uint8)
        self.r.target("out", self.px)
        self.scn = mujoco.MjvScene(model, 4000)

    def _skybox_texture(self):
        m, mjrf = self.model, self.mjrf
        ids = [i for i in range(m.ntex) if m.tex_type[i] == mujoco.mjtTexture.mjTEXTURE_SKYBOX]
        if not ids:
            return None
        i = ids[0]
        w, h, nc = int(m.tex_width[i]), int(m.tex_height[i]), int(m.tex_nchannel[i])
        img = np.asarray(m.tex_data[int(m.tex_adr[i]):int(m.tex_adr[i]) + w * h * nc], np.uint8)
        cfg = mjrf.TextureConfig()
        cfg.width, cfg.height = w, w
        cfg.format = mjrf.PixelFormat.PIXEL_FORMAT_RGB8 if nc == 3 else mjrf.PixelFormat.PIXEL_FORMAT_RGBA8
        cfg.color_space = mjrf.ColorSpace.COLORSPACE_SRGB
        cfg.sampler_type = mjrf.SamplerType.TEXTURE_SKYBOX
        tex = self.ctx.create_texture(cfg)
        td = mjrf.TextureData()
        td.set_image(img.tobytes())
        tex.upload(td)
        return tex

    def render(self, data, cam, spheres=None):
        mujoco.mjv_updateScene(self.model, data, self.opt, None, cam, mujoco.mjtCatBit.mjCAT_ALL, self.scn)
        gl = mujoco.mjv_averageCamera(self.scn.camera[0], self.scn.camera[1])
        self.ms.update(data)
        self.r.render([self.frend.View(scene="scn", target="out", camera=gl)])
        return self.px.copy()

    def close(self):
        pass


def make_backend(name, model, width, height):
    return {"classic": ClassicBackend, "filament": FilamentBackend}[name](model, width, height)
