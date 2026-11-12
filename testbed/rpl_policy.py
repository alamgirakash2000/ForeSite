"""RPL depth-camera walking policy (Amazon FAR, "RPL: Learning Robust Humanoid Perceptive
Locomotion on Challenging Terrains", Apache-2.0) wrapped for any MuJoCo scene, without
RPL's Linux-only sim2sim stack (Unitree DDS bridge, EGL, shared memory, holosoma_inference).

Follows third_party/RPL/rpl_sim2sim (policy.py, inference_presets.py, image_server.py,
bridge.py, config/loco_manip_cam.yaml):
  * 50 Hz policy, 200 Hz physics, PD torques kp/kd from the ONNX metadata, action scale 0.25
    around the stand pose, all 29 joints in Unitree motor order;
  * actor_obs = 11 terms sorted by name (115 values) x 5 frames, time-major, oldest first;
  * two depth cameras on the torso (front, back), 240x135 MuJoCo depth -> bicubic resize to
    48x27 -> clip [0.1, 2.0] m -> scale to [-0.5, 0.5]; rendered at 10 Hz with one frame of
    delay and pushed into a 2-frame history every 5 policy steps;
  * base orientation / angular velocity = pelvis free joint (as the sim2sim bridge publishes).
"""
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import mujoco
import numpy as np
import onnxruntime as ort

RPL_DIR = Path(__file__).resolve().parent.parent / "third_party" / "RPL"
RPL_XML = RPL_DIR / "rpl_sim2sim" / "assets" / "g1_29dof_freebase.xml"
RPL_MODEL = RPL_DIR / "rpl_sim2sim" / "models" / "rpl_holosoma_model_19999.onnx"

DOF_NAMES = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]
KP = np.array((100, 100, 100, 150, 40, 40) * 2 + (200, 40, 40) + (40,) * 14, dtype=np.float64)
KD = np.array((2.0, 2.0, 2.0, 4.0, 2.0, 2.0) * 2 + (5.0, 5.0, 5.0) + (1.0,) * 14)
STAND = np.array((-0.1, 0.0, 0.0, 0.3, -0.2, 0.0) * 2 + (0.0,) * 17)
ACTION_SCALE = 0.25
SIM_DT = 0.005
DECIMATION = 4
CONTROL_DT = SIM_DT * DECIMATION
NOMINAL_HEIGHT = 0.75
HEIGHT_RANGE = (0.45, 0.75)      # training: base_height offset in [-0.3, 0]
WAIST_YAW_RANGE = (-1.0, 1.0)
WAIST_PITCH_RANGE = (-0.5, 1.57)

# obs terms in sorted order with (dim, scale)
ACTOR_TERMS = [("actions", 29, 1.0), ("base_ang_vel", 3, 0.25), ("command_ang_vel", 1, 1.0),
               ("command_base_height", 1, 2.0), ("command_lin_vel", 2, 1.0), ("command_stand", 1, 1.0),
               ("command_waist_dofs", 3, 1.0), ("dof_pos", 29, 1.0), ("dof_vel", 29, 0.05),
               ("projected_gravity", 3, 1.0), ("ref_upper_dof_pos", 14, 1.0)]
ACTOR_HISTORY = 5
DEPTH_HISTORY = 2
DEPTH_INTERVAL = 5
CAMERAS = ("cam_front_depth", "cam_back_depth")
RENDER_W, RENDER_H = 240, 135
DEPTH_W, DEPTH_H = 48, 27
NEAR, FAR = 0.1, 2.0
DEPTH_DELAY = 1


@dataclass
class RPLCommand:
    vx: float = 0.0
    vy: float = 0.0
    yaw_rate: float = 0.0
    walk: bool = False                 # RPL's command_stand: 1 = walking mode, 0 = stance
    height: float = NOMINAL_HEIGHT     # absolute pelvis height command (m)
    waist_yaw: float = 0.0
    waist_pitch: float = 0.0
    arm_ref: np.ndarray = field(default_factory=lambda: np.zeros(14))


def quat_rotate_inverse(q, v):
    w, x, y, z = q
    qv = np.array([x, y, z])
    a = v * (2.0 * w * w - 1.0)
    b = np.cross(qv, v) * w * 2.0
    c = qv * (qv @ v) * 2.0
    return a - b + c


class RPLController:
    def __init__(self, model: mujoco.MjModel, hidden_geom_groups=(4, 5), depth_backend="ray", ray_res=(96, 54)):
        self.model = model
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(RPL_MODEL), so, providers=["CPUExecutionProvider"])
        jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in DOF_NAMES]
        assert min(jids) >= 0, "robot model is missing some G1 29-DoF joints"
        self.qpos_adr = np.array([model.jnt_qposadr[j] for j in jids])
        self.qvel_adr = np.array([model.jnt_dofadr[j] for j in jids])
        act_by_joint = {model.actuator_trnid[a, 0]: a for a in range(model.nu)}
        self.act_ids = np.array([act_by_joint[j] for j in jids])
        self.tau_lim = model.actuator_ctrlrange[self.act_ids, 1].copy()
        self.pelvis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.root_qpos = model.jnt_qposadr[model.body_jntadr[self.pelvis]]
        self.root_qvel = model.jnt_dofadr[model.body_jntadr[self.pelvis]]
        # depth cameras (the payload, hazards and markers live in hidden_geom_groups and are not seen)
        self.cam_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, c) for c in CAMERAS]
        self.depth_backend = depth_backend
        self.visible_groups = np.array([0 if g in hidden_geom_groups else 1 for g in range(6)], np.uint8)
        self.visible_groups[3] = 0                     # same groups the OpenGL renderer draws by default
        if depth_backend == "gl":
            # OpenGL depth (as in RPL's own sim2sim). Opens a hidden window, which freezes the
            # interactive viewer on Windows and runs out of graphics memory in parallel runs.
            self.renderer = mujoco.Renderer(model, height=RENDER_H, width=RENDER_W)
            self.renderer.enable_depth_rendering()
            self.scene_opt = mujoco.MjvOption()
            for g in hidden_geom_groups:
                self.scene_opt.geomgroup[g] = 0
        else:
            # Ray-cast depth (RPL's training also ray-casts its depth images, with Warp): one ray per
            # pixel from the camera centre; z-depth = hit distance / |pixel direction|.
            # Rays are cast on a coarser grid than RPL's 240x135 camera (default 96x54, 2x the 48x27
            # policy input) to stay faster than real time; the resized input differs only slightly.
            self.ray_w, self.ray_h = ray_res
            self._ray_dirs = {}
            for cid in self.cam_ids:
                tan_y = np.tan(np.deg2rad(model.cam_fovy[cid]) / 2)
                tan_x = tan_y * RENDER_W / RENDER_H
                u = (2 * (np.arange(self.ray_w) + 0.5) / self.ray_w - 1) * tan_x
                v = (1 - 2 * (np.arange(self.ray_h) + 0.5) / self.ray_h) * tan_y     # row 0 = top of image
                uu, vv = np.meshgrid(u, v)
                d = np.stack([uu, vv, -np.ones_like(uu)], -1).reshape(-1, 3)    # camera looks along -z
                norm = np.linalg.norm(d, axis=1)
                self._ray_dirs[cid] = (d / norm[:, None], 1.0 / norm)
            n = self.ray_w * self.ray_h
            self._geomid = np.zeros(n, np.int32)
            self._dist = np.zeros(n, np.float64)
        self.reset()

    def reset(self):
        self.last_action = np.zeros(29)
        self.pd_target = STAND.copy()
        self.actor_hist = deque([np.zeros(115, np.float32)] * ACTOR_HISTORY, maxlen=ACTOR_HISTORY)
        blank = np.zeros(len(CAMERAS) * DEPTH_H * DEPTH_W, np.float32)
        self.depth_hist = deque([blank] * DEPTH_HISTORY, maxlen=DEPTH_HISTORY)
        self.depth_delay = deque(maxlen=DEPTH_DELAY + 1)
        self.latest_depth = blank
        self.step_count = 0
        self.depth_images = np.zeros((len(CAMERAS), DEPTH_H, DEPTH_W), np.float32)

    # ------------------------------------------------------------------ depth
    def _camera_depth(self, data, cid):
        if self.depth_backend == "gl":
            self.renderer.update_scene(data, camera=cid, scene_option=self.scene_opt)
            return self.renderer.render()                    # metres (linear depth)
        dirs, zscale = self._ray_dirs[cid]
        vec = dirs @ data.cam_xmat[cid].reshape(3, 3).T
        mujoco.mj_multiRay(self.model, data, data.cam_xpos[cid], vec.reshape(-1), self.visible_groups, 1, -1,
                           self._geomid, self._dist, None, len(dirs), FAR + 1.0)
        depth = np.where(self._dist < 0, FAR + 1.0, self._dist * zscale)
        return depth.reshape(self.ray_h, self.ray_w).astype(np.float32)

    def render_depth(self, data):
        frames = []
        for cid in self.cam_ids:
            d = self._camera_depth(data, cid)
            d = cv2.resize(d, (DEPTH_W, DEPTH_H), interpolation=cv2.INTER_CUBIC)
            d = np.clip(d, NEAR, FAR)
            frames.append((d - NEAR) / (FAR - NEAR) - 0.5)
        return np.stack(frames).astype(np.float32)          # [2, 27, 48]

    # ------------------------------------------------------------------ policy
    def dof_pos(self, data):
        return data.qpos[self.qpos_adr]

    def act(self, data, cmd: RPLCommand):
        """One 50 Hz policy step."""
        q = data.qpos[self.qpos_adr]
        dq = data.qvel[self.qvel_adr]
        quat = data.qpos[self.root_qpos + 3:self.root_qpos + 7]
        ang_vel = data.qvel[self.root_qvel + 3:self.root_qvel + 6]      # body frame (free joint)
        gravity = quat_rotate_inverse(quat, np.array([0.0, 0.0, -1.0]))
        walk = 1.0 if cmd.walk else 0.0
        height = float(np.clip(cmd.height, *HEIGHT_RANGE))
        terms = {
            "actions": self.last_action,
            "base_ang_vel": ang_vel,
            "command_ang_vel": [cmd.yaw_rate * walk],
            "command_base_height": [height],
            "command_lin_vel": [cmd.vx * walk, cmd.vy * walk],
            "command_stand": [walk],
            "command_waist_dofs": [float(np.clip(cmd.waist_yaw, *WAIST_YAW_RANGE)), 0.0,
                                   float(np.clip(cmd.waist_pitch, *WAIST_PITCH_RANGE))],
            "dof_pos": q - STAND,
            "dof_vel": dq,
            "projected_gravity": gravity,
            "ref_upper_dof_pos": cmd.arm_ref,
        }
        frame = np.concatenate([np.asarray(terms[n], np.float64).reshape(-1) * s for n, _, s in ACTOR_TERMS])
        self.actor_hist.append(frame.astype(np.float32))

        if self.step_count % DEPTH_INTERVAL == 0:
            self.depth_delay.append(self.render_depth(data))
            self.depth_images = self.depth_delay[0]          # one 10 Hz frame of delay
            self.depth_hist.append(self.depth_images.reshape(-1))
        self.step_count += 1

        actor = np.concatenate(list(self.actor_hist))
        lower = np.concatenate([actor, np.concatenate(list(self.depth_hist)),
                                np.array([cmd.vx * walk, cmd.vy * walk], np.float32)])
        action = self.session.run(None, {"actor_obs_lower_body": lower[None].astype(np.float32),
                                         "actor_obs_upper_body": actor[None].astype(np.float32)})[0][0]
        action = np.clip(action, -100.0, 100.0)
        self.last_action = action.astype(np.float64)
        self.pd_target = STAND + ACTION_SCALE * self.last_action

    def apply_torques(self, data):
        q = data.qpos[self.qpos_adr]
        dq = data.qvel[self.qvel_adr]
        tau = KP * (self.pd_target - q) - KD * dq
        data.ctrl[self.act_ids] = np.clip(tau, -self.tau_lim, self.tau_lim)


class RPLAdapter:
    """Maps the testbed's Command (testbed/robot.py: vx, heading, height, waist_yaw, waist_pitch)
    to RPL's commands: heading target -> yaw-rate command, vx above 0.05 m/s -> walking mode
    (else stance), height -> pelvis height, waist yaw/pitch -> RPL's waist commands (RPL was
    trained with waist roll fixed at 0). The arms track the carry pose through RPL's
    ref_upper_dof_pos input."""

    decimation = DECIMATION

    def __init__(self, model, arm_ref):
        self.inner = RPLController(model)
        self.arm_ref = np.asarray(arm_ref, float)
        self.pelvis = self.inner.pelvis
        self.reset()

    def reset(self):
        self.inner.reset()
        self.rpl_cmd = RPLCommand(arm_ref=self.arm_ref.copy())

    def act(self, data, cmd):
        c = self.rpl_cmd
        q = data.xquat[self.pelvis]
        yaw = np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        err = np.remainder(cmd.heading - yaw + np.pi, 2 * np.pi) - np.pi
        c.walk = cmd.vx > 0.05
        c.vx = max(cmd.vx, 0.25) if c.walk else 0.0      # RPL's training dead-band is 0.2 m/s
        c.vy = 0.0
        c.yaw_rate = float(np.clip(1.5 * err, -0.8, 0.8))     # trained range is +-1.0 rad/s
        c.height = cmd.height
        c.waist_yaw = cmd.waist_yaw
        c.waist_pitch = cmd.waist_pitch
        self.inner.act(data, c)

    def apply_torques(self, data):
        self.inner.apply_torques(data)
