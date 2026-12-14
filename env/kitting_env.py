"""Seeded Gymnasium environment for the Kitting Cell v0 task. Contract: docs/STATUS.md."""
from __future__ import annotations

import os
import sys

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")  # headless rendering on Linux/Colab; Windows uses the default (wgl)

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from env import scene as S

CONDITIONS = ["nominal", "new_positions", "distractor", "lighting_camera", "tray_offset"]
# Harder, still seeded, conditions (added so the comparison separates policies; not in the original spec):
HARD_CONDITIONS = ["clutter", "part_variants", "sensor_noise"]
# Held-out stress conditions, defined by eval/splits.py (frozen; nobody tunes against them):
HELDOUT_CONDITIONS = ["depth_noise", "same_color_distractor", "touching_parts", "lying_cylinder", "size_variation",
                      "color_shift", "tray_rotated"]
ALL_CONDITIONS = CONDITIONS + HARD_CONDITIONS + HELDOUT_CONDITIONS
CONTROL_HZ = 30
SUBSTEPS = 20                       # physics at 600 Hz -> 20 substeps per 30 Hz control step
TIMESTEP = 1.0 / (CONTROL_HZ * SUBSTEPS)
HOME_QPOS = np.array([0.0, -1.2, 1.1, 1.3, np.pi / 2, 0.6], dtype=np.float64)
GRIPPER_CLOSED_THRESH = 0.35        # gripper command below this counts as "closing" for grasp_attempted
TASK = "kit the parts into the tray"
MIN_PART_SEP = 0.055               # m between spawned part centres (0.05 with the distractor)


class KittingEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": CONTROL_HZ}

    def __init__(self, condition: str = "nominal", seed: int | None = None, image_size=(240, 320),
                 render_mode: str | None = "rgb_array", max_sim_seconds: float = 60.0, render_cameras: bool = True,
                 overhead_depth: bool = False, part_set: str = "blocks"):
        if condition not in ALL_CONDITIONS:
            raise ValueError(f"unknown condition {condition!r}; expected one of {ALL_CONDITIONS}")
        self.condition = condition
        self.render_mode = render_mode
        self.image_size = tuple(image_size)
        self.max_sim_seconds = float(max_sim_seconds)
        self.render_cameras = render_cameras
        self.overhead_depth = overhead_depth
        self.part_set = part_set
        self._seed = seed

        spec = S.build_spec(part_set=part_set)
        target_types, distractor_type = S.PART_SETS[part_set]
        spec.option.timestep = TIMESTEP
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        m = self.model

        self.joint_qadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in S.JOINT_NAMES])
        self.ctrl_lo = m.actuator_ctrlrange[:, 0].astype(np.float32)
        self.ctrl_hi = m.actuator_ctrlrange[:, 1].astype(np.float32)

        self.part_names = [pt.name for pt in target_types] + ["distractor"]
        self.part_types = list(target_types) + [distractor_type]
        self.part_body = [m.body(n).id for n in self.part_names]
        self.part_geom = [m.geom(f"{n}_geom").id for n in self.part_names]
        # every colliding geom of every part -> part index (mesh parts collide through several convex pieces;
        # part_geom holds the primitive each part is sized by, which for mesh parts doesn't collide)
        self.geom_part = {g: i for i, b in enumerate(self.part_body)
                          for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g] | m.geom_conaffinity[g]}
        self.part_qadr = [m.jnt_qposadr[m.joint(f"{n}_free").id] for n in self.part_names]
        self.part_dadr = [m.jnt_dofadr[m.joint(f"{n}_free").id] for n in self.part_names]
        self.pad_geoms = {m.geom("fixed_pad").id, m.geom("moving_pad").id}
        self.tray_body = m.body("tray").id
        self.table_geom = m.geom("table").id
        self.floor_geom = m.geom("floor").id
        self.tcp_site = m.site("tcp").id
        arm_root = m.body("shoulder").id
        self.arm_bodies = {b for b in range(m.nbody) if self._is_descendant(b, arm_root)}

        # nominal values for randomisation knobs
        self._nom_tray_pos = m.body_pos[self.tray_body].copy()
        self._nom_tray_quat = m.body_quat[self.tray_body].copy()
        self._nom_geom_type = m.geom_type.copy()
        self._nom_light_pos = m.light_pos.copy()
        self._nom_light_dir = m.light_dir.copy()
        self._nom_light_diffuse = m.light_diffuse.copy()
        self._nom_cam_pos = m.cam_pos.copy()
        self._nom_cam_quat = m.cam_quat.copy()
        self._nom_geom_size = m.geom_size.copy()
        self._nom_geom_rbound = m.geom_rbound.copy()
        self._nom_geom_aabb = m.geom_aabb.copy()
        self._nom_geom_rgba = m.geom_rgba.copy()
        self._nom_body_mass = m.body_mass.copy()
        self._nom_body_inertia = m.body_inertia.copy()
        self._overhead_cam = m.camera("overhead").id
        self._wrist_cam = m.camera("wrist").id

        H, W = self.image_size
        obs_spaces = {
            "state": spaces.Box(-np.pi, np.pi, shape=(6,), dtype=np.float32),
            "overhead": spaces.Box(0, 255, shape=(H, W, 3), dtype=np.uint8),
            "wrist": spaces.Box(0, 255, shape=(H, W, 3), dtype=np.uint8),
        }
        if overhead_depth:
            obs_spaces["overhead_depth"] = spaces.Box(0, 10, shape=(H, W), dtype=np.float32)
        self.observation_space = spaces.Dict(obs_spaces)
        self._depth_renderer = None
        self.action_space = spaces.Box(self.ctrl_lo, self.ctrl_hi, dtype=np.float32)
        self._renderer = None
        self.rng = np.random.default_rng(seed)
        self.distractor_active = False
        self._prev_grip_cmd = HOME_QPOS[5]
        self._collision = False
        self._target_count = len(target_types)

    # ------------------------------------------------------------------ helpers
    def _scale_part(self, i: int, k: float):
        m = self.model
        g, b = self.part_geom[i], self.part_body[i]
        box = self.part_shape(i) == "box"
        lim = 0.0145 if box else 0.0135       # stay graspable
        k = min(k, lim / max(m.geom_size[g][:2] if box else m.geom_size[g][:1]))
        m.geom_size[g] *= k
        m.geom_rbound[g] *= k
        m.geom_aabb[g][3:] *= k
        m.body_mass[b] *= k ** 3
        m.body_inertia[b] *= k ** 5

    def part_size(self, i: int) -> np.ndarray:
        """Current MuJoCo half-sizes of part i (box: hx,hy,hz; cylinder: r, half-height, 0). Varies per episode
        under `part_variants`; equals PartType.size otherwise."""
        return self.model.geom_size[self.part_geom[i]].copy()

    def part_shape(self, i: int) -> str:
        """"box" or "cylinder" (current geom type; the same-colour distractor changes shape per episode)."""
        return "box" if self.model.geom_type[self.part_geom[i]] == mujoco.mjtGeom.mjGEOM_BOX else "cylinder"

    def part_half_height(self, i: int) -> float:
        sz = self.part_size(i)
        return float(sz[2] if self.part_shape(i) == "box" else sz[1])

    def _is_descendant(self, b: int, root: int) -> bool:
        while b > 0:
            if b == root:
                return True
            b = self.model.body_parentid[b]
        return False

    @property
    def slot_positions(self) -> np.ndarray:
        """(6, 3) world positions of slot floor centres (accounts for tray offset and rotation)."""
        tray = self.model.body_pos[self.tray_body]
        off = S.slot_offsets() @ self._tray_R2().T
        z = tray[2] + S.TRAY_FLOOR_T
        return np.column_stack([tray[0] + off[:, 0], tray[1] + off[:, 1], np.full(len(off), z)])

    @property
    def tray_yaw(self) -> float:
        q = self.model.body_quat[self.tray_body]
        return float(2 * np.arctan2(q[3], q[0]))

    def _tray_R2(self) -> np.ndarray:
        c, s_ = np.cos(self.tray_yaw), np.sin(self.tray_yaw)
        return np.array([[c, -s_], [s_, c]])

    def _set_part_pose(self, i: int, pos, yaw: float = 0.0):
        a = self.part_qadr[i]
        self.data.qpos[a:a + 3] = pos
        self.data.qpos[a + 3:a + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        da = self.part_dadr[i]
        self.data.qvel[da:da + 6] = 0

    def _sample_source_positions(self, n: int, widened: bool, avoid=(), clutter: bool = False) -> list[np.ndarray]:
        c, h = S.SOURCE_CENTER, S.SOURCE_HALF
        if clutter:   # parts clustered and nearly touching (centres 3.0-3.6 cm apart)
            h = np.array([0.025, 0.025])
        touching = self.condition == "touching_parts"
        if touching:  # parts touching or nearly touching
            h = np.array([0.02, 0.02])
        for _attempt in range(500):          # restart the whole set if greedy placement gets stuck
            pts: list[np.ndarray] = []
            for _ in range(200):
                if len(pts) == n:
                    break
                if widened:
                    # "new positions": the ring between the nominal box and a 1.6x larger box, kept reachable
                    p = c + self.rng.uniform(-1.6, 1.6, 2) * h
                    inside_nominal = np.all(np.abs(p - c) <= h)
                    r = np.linalg.norm(p)
                    if inside_nominal or not (0.15 <= r <= 0.27) or p[1] < 0.035:
                        continue
                else:
                    p = c + self.rng.uniform(-1, 1, 2) * h
                sep = MIN_PART_SEP if n <= self._target_count else 0.05
                if clutter:
                    sep = 0.030
                if touching:
                    sep = 0.025
                if all(np.linalg.norm(p - q) > sep for q in list(pts) + list(avoid)):
                    pts.append(p)
            if len(pts) == n:
                return pts
        raise RuntimeError("could not sample non-overlapping part positions")

    # ------------------------------------------------------------------ randomisation
    def _apply_condition(self):
        m, rng = self.model, self.rng
        m.body_pos[self.tray_body] = self._nom_tray_pos
        m.body_quat[self.tray_body] = self._nom_tray_quat
        m.geom_type[:] = self._nom_geom_type
        m.light_pos[:] = self._nom_light_pos
        m.light_dir[:] = self._nom_light_dir
        m.light_diffuse[:] = self._nom_light_diffuse
        m.cam_pos[:] = self._nom_cam_pos
        m.cam_quat[:] = self._nom_cam_quat
        m.geom_size[:] = self._nom_geom_size
        m.geom_rbound[:] = self._nom_geom_rbound
        m.geom_aabb[:] = self._nom_geom_aabb
        m.geom_rgba[:] = self._nom_geom_rgba
        m.body_mass[:] = self._nom_body_mass
        m.body_inertia[:] = self._nom_body_inertia
        self.distractor_active = self.condition in ("distractor", "same_color_distractor")

        if self.condition == "tray_rotated":
            ang = rng.uniform(0, 2 * np.pi)
            m.body_pos[self.tray_body][:2] += rng.uniform(0.005, 0.02) * np.array([np.cos(ang), np.sin(ang)])
            yaw = rng.uniform(-np.deg2rad(15), np.deg2rad(15))
            m.body_quat[self.tray_body] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        if self.condition == "size_variation":
            for i in range(len(self.part_names)):
                self._scale_part(i, rng.uniform(0.8, 1.2))
        if self.condition == "color_shift":
            import colorsys
            for i in range(self._target_count):
                g = self.part_geom[i]
                h, l_, sat = colorsys.rgb_to_hls(*m.geom_rgba[g][:3])
                h = (h + rng.choice([-1, 1]) * rng.uniform(0.04, 0.09)) % 1.0
                l_ = np.clip(l_ * rng.uniform(0.7, 1.3), 0.1, 0.8)
                sat = np.clip(sat * rng.uniform(0.6, 1.0), 0, 1)
                m.geom_rgba[g][:3] = colorsys.hls_to_rgb(h, l_, sat)
        if self.condition == "same_color_distractor":
            # distractor with a target's colour but a different shape (no slot for it)
            t = int(rng.integers(self._target_count))
            g = self.part_geom[self._target_count]
            m.geom_rgba[g] = m.geom_rgba[self.part_geom[t]]
            if self.part_types[t].geom == "box":       # copy a box colour -> short wide disc
                m.geom_type[g] = mujoco.mjtGeom.mjGEOM_CYLINDER
                m.geom_size[g] = [0.013, 0.008, 0]
            else:                                      # copy the cylinder colour -> flat rectangular block
                m.geom_type[g] = mujoco.mjtGeom.mjGEOM_BOX
                m.geom_size[g] = [0.016, 0.009, 0.008]
            m.geom_rbound[g] = float(np.linalg.norm(m.geom_size[g]))
            m.geom_aabb[g][3:] = m.geom_size[g] if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX else \
                [m.geom_size[g][0], m.geom_size[g][0], m.geom_size[g][1]]
        if self.condition == "part_variants":
            # unfamiliar part variants: each target part scaled 0.85-1.15x (width capped to fit the gripper),
            # colour shifted within its colour family, mass scaled with volume
            for i in range(self._target_count):
                g, b = self.part_geom[i], self.part_body[i]
                k = rng.uniform(0.85, 1.15)
                if self.part_types[i].mesh is not None:
                    # mesh parts can't be rescaled at runtime: vary mass/inertia (+-15%) only
                    m.body_mass[b] *= k
                    m.body_inertia[b] *= k
                    continue
                if self.part_types[i].geom == "box":
                    k = min(k, 0.0145 / max(m.geom_size[g][:2]))
                else:
                    k = min(k, 0.0135 / m.geom_size[g][0])
                m.geom_size[g] *= k
                m.geom_rbound[g] *= k
                m.geom_aabb[g][3:] *= k
                m.body_mass[b] *= k ** 3
                m.body_inertia[b] *= k ** 5
                rgb = m.geom_rgba[g][:3] + rng.uniform(-0.15, 0.15, 3)
                m.geom_rgba[g][:3] = np.clip(rgb, 0, 1)

        if self.condition == "tray_offset":
            ang = rng.uniform(0, 2 * np.pi)
            mag = rng.uniform(0.01, 0.025)
            m.body_pos[self.tray_body][:2] += mag * np.array([np.cos(ang), np.sin(ang)])
        if self.condition == "lighting_camera":
            m.light_pos[:] += rng.uniform(-0.25, 0.25, m.light_pos.shape)
            m.light_diffuse[:] *= rng.uniform(0.5, 1.4, (m.nlight, 1))
            for cam, dpos, dang in ((self._overhead_cam, 0.02, 3.0), (self._wrist_cam, 0.004, 3.0)):
                m.cam_pos[cam] += rng.uniform(-dpos, dpos, 3)
                axis = rng.normal(size=3)
                axis /= np.linalg.norm(axis)
                dq = np.zeros(4)
                mujoco.mju_axisAngle2Quat(dq, axis, np.deg2rad(rng.uniform(-dang, dang)))
                q = np.zeros(4)
                mujoco.mju_mulQuat(q, self._nom_cam_quat[cam], dq)
                m.cam_quat[cam] = q

    def _place_parts(self):
        n = self._target_count + (1 if self.distractor_active else 0)
        pts = self._sample_source_positions(n, widened=self.condition == "new_positions",
                                            clutter=self.condition in ("clutter", "touching_parts"))
        for i in range(len(self.part_names)):
            if i < self._target_count or (i == self._target_count and self.distractor_active):
                p = pts[i]
                pt = self.part_types[i]
                self._set_part_pose(i, [p[0], p[1], S.TABLE_TOP_Z + self.part_half_height(i) + 0.0005],
                                    yaw=self.rng.uniform(-np.pi, np.pi))
            else:
                self._set_part_pose(i, S.PARK_POS + np.array([0.1 * i, 0, 0]))
        if self.condition == "lying_cylinder":
            i = next(j for j in range(self._target_count) if self.part_shape(j) == "cylinder")
            p, yaw = pts[i], self.rng.uniform(-np.pi, np.pi)
            a = self.part_qadr[i]
            r = self.part_size(i)[0]
            # rotate 90 deg about the horizontal axis at `yaw`: cylinder axis lies flat on the table
            q_tilt = np.zeros(4)
            mujoco.mju_axisAngle2Quat(q_tilt, np.array([np.cos(yaw), np.sin(yaw), 0.0]), np.pi / 2)
            self.data.qpos[a:a + 3] = [p[0], p[1], S.TABLE_TOP_Z + r + 0.0005]
            self.data.qpos[a + 3:a + 7] = q_tilt

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        elif self._seed is not None and not hasattr(self, "_seeded_once"):
            self.rng = np.random.default_rng(self._seed)
        self._seeded_once = True
        mujoco.mj_resetData(self.model, self.data)
        self._apply_condition()
        self.data.qpos[self.joint_qadr] = HOME_QPOS
        self.data.ctrl[:] = HOME_QPOS
        self._place_parts()
        mujoco.mj_forward(self.model, self.data)
        for _ in range(int(0.2 / TIMESTEP)):   # settle parts
            mujoco.mj_step(self.model, self.data)
        self.data.time = 0.0
        self._prev_grip_cmd = HOME_QPOS[5]
        self._collision = False
        return self._get_obs(), self._get_info(grasp_attempted=False)

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(6), self.ctrl_lo, self.ctrl_hi)
        self.data.ctrl[:] = a
        collided = False
        for _ in range(SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
            collided |= self._arm_collision()
        grasp_attempted = bool(self._prev_grip_cmd >= GRIPPER_CLOSED_THRESH > a[5])
        self._prev_grip_cmd = a[5]
        self._collision = collided
        info = self._get_info(grasp_attempted=grasp_attempted)
        reward = float(info["parts_placed"])
        terminated = bool(info["success"])
        truncated = bool(info["sim_time"] >= self.max_sim_seconds)
        return self._get_obs(), reward, terminated, truncated, info

    def respawn_parts(self) -> dict:
        """Long-run helper: put the target parts (and distractor if active) back in the source area without
        resetting the arm or the clock. Returns the fresh info dict."""
        tcp = self.data.site_xpos[self.tcp_site][:2]
        n = self._target_count + (1 if self.distractor_active else 0)
        pts = self._sample_source_positions(n, widened=self.condition == "new_positions", avoid=[tcp],
                                            clutter=self.condition == "clutter")
        for i in range(n):
            pt = self.part_types[i]
            self._set_part_pose(i, [pts[i][0], pts[i][1], S.TABLE_TOP_Z + self.part_half_height(i) + 0.0005],
                                yaw=self.rng.uniform(-np.pi, np.pi))
        mujoco.mj_forward(self.model, self.data)
        return self._get_info(grasp_attempted=False)

    def render(self):
        return self._render_cam("overhead")

    def close(self):
        for r in (self._renderer, self._depth_renderer):
            if r is not None:
                r.close()
        self._renderer = self._depth_renderer = None

    # ------------------------------------------------------------------ observation / info
    def _render_cam(self, cam: str) -> np.ndarray:
        if self._renderer is None:
            H, W = self.image_size
            self._renderer = mujoco.Renderer(self.model, H, W)
        self._renderer.update_scene(self.data, camera=cam)
        return self._renderer.render().copy()

    def _render_depth(self) -> np.ndarray:
        if self._depth_renderer is None:
            H, W = self.image_size
            self._depth_renderer = mujoco.Renderer(self.model, H, W)
            self._depth_renderer.enable_depth_rendering()
        self._depth_renderer.update_scene(self.data, camera="overhead")
        return self._depth_renderer.render().astype(np.float32).copy()   # metres along the optical axis

    def _get_obs(self) -> dict:
        state = self.data.qpos[self.joint_qadr].astype(np.float32)
        H, W = self.image_size
        if self.render_cameras:
            obs = {"state": state, "overhead": self._render_cam("overhead"), "wrist": self._render_cam("wrist")}
            if self.overhead_depth:
                obs["overhead_depth"] = self._render_depth()
        else:
            z = np.zeros((H, W, 3), np.uint8)
            obs = {"state": state, "overhead": z, "wrist": z}
            if self.overhead_depth:
                obs["overhead_depth"] = np.zeros((H, W), np.float32)
        if self.condition == "sensor_noise":
            obs = self._add_sensor_noise(obs)
        if self.condition == "depth_noise" and self.render_cameras and "overhead_depth" in obs:
            obs["overhead_depth"] = self._structured_depth_noise(obs["overhead_depth"], obs["overhead"])
        return obs

    def _structured_depth_noise(self, d: np.ndarray, rgb: np.ndarray) -> np.ndarray:
        """Held-out `depth_noise`: realistic structured-light/ToF artefacts. Noise sigma grows with range
        (1 mm at 0.3 m -> ~4 mm at the table), holes along depth edges (60%), dropouts on dark surfaces (30%)."""
        rng = self.rng
        gy, gx = np.gradient(d)                 # edges from the clean depth
        edges = np.hypot(gx, gy) > 0.004
        d = d.copy()
        sigma = 0.001 + 0.003 * np.clip((d - 0.3) / 0.12, 0, None) ** 2
        d += rng.normal(0, 1, d.shape).astype(np.float32) * sigma.astype(np.float32)
        dark = rgb.astype(np.float32).mean(axis=2) < 45
        drop = (edges & (rng.random(d.shape) < 0.6)) | (dark & (rng.random(d.shape) < 0.3))
        d[drop] = 0.0
        return d

    def _add_sensor_noise(self, obs: dict) -> dict:
        """Seeded sensor noise: RGB gaussian (sigma 8/255) + per-frame gain jitter, depth gaussian (2 mm) with 1%
        dropouts (0 = no return, as on real depth cameras), joint encoder noise (sigma 0.003 rad)."""
        rng = self.rng
        obs = dict(obs)
        obs["state"] = (obs["state"] + rng.normal(0, 0.003, 6)).astype(np.float32)
        if self.render_cameras:
            for k in ("overhead", "wrist"):
                img = obs[k].astype(np.float32) * rng.uniform(0.9, 1.1) + rng.normal(0, 8, obs[k].shape)
                obs[k] = np.clip(img, 0, 255).astype(np.uint8)
            if "overhead_depth" in obs:
                d = obs["overhead_depth"] + rng.normal(0, 0.002, obs["overhead_depth"].shape).astype(np.float32)
                d[rng.random(d.shape) < 0.01] = 0.0
                obs["overhead_depth"] = d
        return obs

    def _arm_collision(self) -> bool:
        """Arm (excluding finger pads touching a part) in contact with table/tray/floor or with a part
        using a non-pad geom."""
        d, m = self.data, self.model
        for k in range(d.ncon):
            c = d.contact[k]
            g1, g2 = c.geom1, c.geom2
            b1, b2 = m.geom_bodyid[g1], m.geom_bodyid[g2]
            a1, a2 = b1 in self.arm_bodies, b2 in self.arm_bodies
            if a1 == a2:
                continue
            arm_g, other_g = (g1, g2) if a1 else (g2, g1)
            if other_g in self.geom_part:
                if arm_g in self.pad_geoms:
                    continue           # fingers touching a part = grasping, fine
                return True
            if c.dist < -0.002:        # arm pressing into table / tray / floor
                return True
        return False

    def _held_part(self) -> int | None:
        d, m = self.data, self.model
        touching = {}
        for k in range(d.ncon):
            c = d.contact[k]
            for pg, og in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if pg in self.pad_geoms and og in self.geom_part:
                    touching.setdefault(self.geom_part[og], set()).add(pg)   # keyed by part, not geom
        for i, pads in touching.items():
            if len(pads) == 2:
                if self.data.xpos[self.part_body[i]][2] > S.TABLE_TOP_Z + self.part_half_height(i) + 0.003:
                    return i
        return None

    def _part_slot(self, i: int, slots: np.ndarray):
        """Return (slot_index or None, seated) for part i."""
        p = self.data.xpos[self.part_body[i]]
        pt = self.part_types[i]
        rel = (slots[:, :2] - p[:2]) @ self._tray_R2()      # in the tray frame
        k = int(np.argmin(np.linalg.norm(rel, axis=1)))
        inner = S.CELL_PITCH / 2 - S.WALL_T / 2
        in_cell = np.all(np.abs(rel[k]) < inner)
        low = p[2] < slots[k, 2] + S.WALL_H + 0.03
        if not (in_cell and low):
            return None, False
        R = self.data.xmat[self.part_body[i]].reshape(3, 3)
        if self.part_shape(i) == "cylinder":
            upright = abs(R[2, 2]) > 0.9
            half_z = self.part_size(i)[1]
        else:
            upright = np.max(np.abs(R[2])) > 0.9          # any face down is fine for a box
            half_z = float(np.abs(R[2]) @ self.part_size(i))
        # fitted pockets (industrial parts): a part caught on the locating lip (e.g. a hex nut rotated off its
        # pocket) sits 2-4 mm high, so seating needs a tighter height tolerance than the open cells
        tol = 0.004
        if pt.pocket is not None:
            tol, half_z = 0.0015, pt.grasp["rest_z"]
        resting = abs(p[2] - (slots[k, 2] + half_z)) < tol
        centred = np.all(np.abs(rel[k]) < inner - 0.004)
        vel = np.linalg.norm(self.data.qvel[self.part_dadr[i]:self.part_dadr[i] + 3])
        seated = bool(upright and resting and centred and vel < 0.05)
        return k, seated

    def _get_info(self, grasp_attempted: bool) -> dict:
        slots = self.slot_positions
        held = self._held_part()
        parts, placed, all_ok, any_drop = [], 0, True, False
        n_active = self._target_count + (1 if self.distractor_active else 0)
        for i in range(n_active):
            p = self.data.xpos[self.part_body[i]].copy()
            q = self.data.xquat[self.part_body[i]].copy()
            is_distr = i >= self._target_count
            slot, seated = self._part_slot(i, slots)
            correct = (not is_distr) and slot is not None and S.slot_type(slot) == i
            on_table = bool(p[2] > S.TABLE_TOP_Z - 0.03 and abs(p[0] - 0.15) < 0.45 and abs(p[1]) < 0.45)
            any_drop |= not on_table
            if correct and seated and held != i:
                placed += 1
            elif not is_distr:
                all_ok = False
            if is_distr and slot is not None:
                all_ok = False
            parts.append({
                "id": i, "name": self.part_names[i], "type": self.part_types[i].name, "pos": p, "quat": q,
                "held": held == i, "slot": slot, "correct_slot": bool(correct), "seated": bool(seated),
                "on_table": on_table, "is_distractor": is_distr,
            })
        success = bool(all_ok and not any_drop and held is None)
        return {
            "sim_time": float(self.data.time), "success": success, "parts_placed": placed,
            "gripper_holding": None if held is None else self.part_names[held],
            "parts": parts,
            "slots": [{"index": k, "type": self.part_types[S.slot_type(k)].name, "pos": slots[k]} for k in range(len(slots))],
            "collision": bool(self._collision), "grasp_attempted": grasp_attempted,
            "tcp_pos": self.data.site_xpos[self.tcp_site].copy(),
        }


def make_env(condition: str = "nominal", seed: int | None = None, image_size=(240, 320),
             render_mode: str | None = "rgb_array", max_sim_seconds: float = 60.0,
             render_cameras: bool = True, overhead_depth: bool = False, part_set: str = "blocks") -> KittingEnv:
    """part_set: "blocks" (default, coloured primitives) | "industrial" (ISO bolt / nut / shaft coupler, M12 nut
    distractor, fitted tray pockets; env/assets/parts/README.md)."""
    return KittingEnv(condition=condition, seed=seed, image_size=image_size, render_mode=render_mode,
                      max_sim_seconds=max_sim_seconds, render_cameras=render_cameras,
                      overhead_depth=overhead_depth, part_set=part_set)
