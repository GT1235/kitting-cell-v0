"""Overhead RGB-D perception: colour segmentation + depth -> part poses and the tray pose.

Only uses the overhead RGB image, the overhead depth image and the camera calibration. Prior knowledge is
limited to what a station integrator would put in a config file: part colours and sizes, the tray's footprint and
its 2x3 slot layout (column c holds part type c), and the table height.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from matplotlib.colors import rgb_to_hsv
from scipy import ndimage

from env import scene as S

from .camera import Calibration

# Hue windows (0..1) for the three target types. Yellow (the distractor, and the arm) is deliberately absent.
HUE = {
    "red_cube": ((0.93, 1.0), (0.0, 0.05)),
    "blue_cylinder": ((0.55, 0.72),),
    "green_block": ((0.25, 0.45),),
}
MIN_SAT, MIN_VAL = 0.45, 0.12
PART_MIN_Z = 0.010       # m above the table: rejects the tray's translucent slot markers (z ~ 4.5 mm)
PART_MAX_Z = 0.040       # m: anything higher is a part in the air (held) or the arm itself
ARM_Z = 0.045            # m: pixels above this are the arm (used for occlusion checks)
MIN_PIXELS = 25
TOP_BAND = 0.004         # m: pixels within this of the blob's highest point form its top face
TRAY_BAND = (0.002, 0.020)

PART_BY_NAME = {pt.name: (k, pt) for k, pt in enumerate(S.PART_TYPES)}
TRAY_HALF = np.array([S.TRAY_ROWS * S.CELL_PITCH[0] / 2 + S.WALL_T / 2,
                      S.TRAY_COLS * S.CELL_PITCH[1] / 2 + S.WALL_T / 2])


@dataclass
class PartObs:
    type: str
    type_idx: int
    pos: np.ndarray          # (3,) estimated part centre, world
    yaw: float               # box face yaw (mod pi/2) or 0 for cylinders
    top_z: float
    pixels: int
    occluded: bool           # blob touches the arm in the image: estimate may be partial
    slot: int | None = None  # tray slot the part sits in (None = not in the tray)
    in_correct_slot: bool = False
    seated: bool = False


@dataclass
class Scene:
    parts: dict = field(default_factory=dict)        # type name -> PartObs (largest blob of that colour)
    tray_center: np.ndarray | None = None
    tray_ok: bool = False
    arm_mask: np.ndarray | None = None
    obstacles: list = field(default_factory=list)    # xy of other objects on the table (e.g. the distractor)


def _hue_mask(h, ranges):
    m = np.zeros(h.shape, bool)
    for lo, hi in ranges:
        m |= (h >= lo) & (h <= hi)
    return m


def min_area_yaw(xy: np.ndarray, step_deg: float = 1.0) -> float:
    """Yaw (mod pi/2) of the minimum-area bounding rectangle of 2-D points."""
    if len(xy) < 5:
        return 0.0
    c = xy - xy.mean(0)
    th = np.deg2rad(np.arange(0, 90, step_deg))
    cs, sn = np.cos(th), np.sin(th)
    a = c[:, :1] * cs + c[:, 1:] * sn
    b = -c[:, :1] * sn + c[:, 1:] * cs
    area = np.ptp(a, axis=0) * np.ptp(b, axis=0)
    # refine around the best coarse angle
    k = int(np.argmin(area))
    fine = th[k] + np.deg2rad(np.linspace(-step_deg, step_deg, 21))
    a = c[:, :1] * np.cos(fine) + c[:, 1:] * np.sin(fine)
    b = -c[:, :1] * np.sin(fine) + c[:, 1:] * np.cos(fine)
    area = np.ptp(a, axis=0) * np.ptp(b, axis=0)
    return float(fine[int(np.argmin(area))] % (np.pi / 2))


class Perception:
    def __init__(self, calib: Calibration):
        self.calib = calib
        self._pc_cache = None

    def tray_from_cloud(self, pts: np.ndarray, rgb_sat: np.ndarray, arm: np.ndarray):
        z = pts[..., 2]
        band = (z > TRAY_BAND[0]) & (z < TRAY_BAND[1]) & (rgb_sat < MIN_SAT) & ~arm
        lab, n = ndimage.label(band)
        if n == 0:
            return None
        sizes = ndimage.sum(band, lab, range(1, n + 1))
        k = int(np.argmax(sizes)) + 1
        if sizes[k - 1] < 400:
            return None
        xy = pts[lab == k][:, :2]
        lo, hi = np.percentile(xy, 0.5, axis=0), np.percentile(xy, 99.5, axis=0)
        centre = (lo + hi) / 2
        size_ok = np.all(np.abs((hi - lo) / 2 - TRAY_HALF) < 0.012)
        return centre, bool(size_ok)

    def slots(self, tray_center) -> np.ndarray:
        off = S.slot_offsets()
        z = S.TABLE_TOP_Z + S.TRAY_FLOOR_T
        return np.column_stack([tray_center[0] + off[:, 0], tray_center[1] + off[:, 1], np.full(len(off), z)])

    def __call__(self, rgb: np.ndarray, depth: np.ndarray, tray_center=None) -> Scene:
        pts = self.calib.point_cloud(depth)
        z = pts[..., 2]
        hsv = rgb_to_hsv(rgb.astype(np.float32) / 255.0)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        arm = z > ARM_Z
        arm_near = ndimage.binary_dilation(arm, iterations=3)
        scene = Scene(arm_mask=arm)

        if tray_center is None:
            t = self.tray_from_cloud(pts, s, arm)
            if t is not None:
                scene.tray_center, scene.tray_ok = t
        else:
            scene.tray_center, scene.tray_ok = np.asarray(tray_center, float), True
        slots = self.slots(scene.tray_center) if scene.tray_center is not None else None

        colour_ok = (s > MIN_SAT) & (v > MIN_VAL) & (z > PART_MIN_Z) & (z < PART_MAX_Z)
        for name, ranges in HUE.items():
            m = colour_ok & _hue_mask(h, ranges)
            m = ndimage.binary_opening(m, iterations=1)
            lab, n = ndimage.label(m)
            if n == 0:
                continue
            sizes = ndimage.sum(m, lab, range(1, n + 1))
            k = int(np.argmax(sizes)) + 1
            if sizes[k - 1] < MIN_PIXELS:
                continue
            blob = lab == k
            P = pts[blob]
            top_z = float(np.max(P[:, 2]))
            top = P[P[:, 2] > top_z - TOP_BAND]
            idx, pt = PART_BY_NAME[name]
            yaw = min_area_yaw(top[:, :2]) if pt.geom == "box" else 0.0
            xy = top[:, :2].mean(0)
            if pt.geom == "box" and len(top) >= 5:
                # centre of the min-area rectangle (robust to a partly visible side face)
                c, sn = np.cos(yaw), np.sin(yaw)
                a = top[:, 0] * c + top[:, 1] * sn
                b = -top[:, 0] * sn + top[:, 1] * c
                ac, bc = (a.min() + a.max()) / 2, (b.min() + b.max()) / 2
                xy = np.array([ac * c - bc * sn, ac * sn + bc * c])
            # top face of a resting part is a full face; the centre is half a height below
            pos = np.array([xy[0], xy[1], top_z - pt.half_height])
            po = PartObs(type=name, type_idx=idx, pos=pos, yaw=yaw, top_z=top_z, pixels=int(sizes[k - 1]),
                         occluded=bool(np.any(blob & arm_near)))
            if slots is not None:
                rel = slots[:, :2] - xy
                j = int(np.argmin(np.linalg.norm(rel, axis=1)))
                inner = S.CELL_PITCH / 2 - S.WALL_T / 2
                if np.all(np.abs(rel[j]) < inner):
                    po.slot = j
                    po.in_correct_slot = S.slot_type(j) == idx
                    expected_top = slots[j, 2] + 2 * pt.half_height
                    po.seated = abs(top_z - expected_top) < 0.006 and np.all(np.abs(rel[j]) < inner - 0.004)
            scene.parts[name] = po

        # anything else part-sized and saturated (the yellow distractor) is an obstacle for the jaws, not a target
        other = colour_ok & ~arm_near & ~np.any([_hue_mask(h, r) for r in HUE.values()], axis=0)
        other = ndimage.binary_opening(other, iterations=1)
        lab, n = ndimage.label(other)
        for k in range(1, n + 1):
            blob = lab == k
            if blob.sum() >= MIN_PIXELS:
                scene.obstacles.append(pts[blob][:, :2].mean(0))
        return scene
