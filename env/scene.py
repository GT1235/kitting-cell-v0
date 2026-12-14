"""Builds the Kitting Cell v0 MuJoCo model: SO-101 arm + table + parts + 2x3 tray + cameras.

The arm comes unmodified from TheRobotStudio/SO-ARM100 (Simulation/SO101/so101_new_calib.xml, Apache-2.0).
Everything else is added programmatically with MjSpec so the layout numbers live in one place.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

ASSET_DIR = Path(__file__).parent / "assets" / "so101"
PARTS_DIR = Path(__file__).parent / "assets" / "parts"
ROBOT_XML = ASSET_DIR / "so101_new_calib.xml"

JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


@dataclass(frozen=True)
class PartType:
    name: str
    geom: str            # "box" | "cylinder"   (for mesh parts: the primitive the part is approximated by)
    size: tuple          # MuJoCo half-sizes (box: hx,hy,hz; cylinder: r, half-height)
    rgba: tuple
    mass: float
    # ---- mesh parts (part_set="industrial"); None/defaults for the primitive blocks ----
    mesh: str | None = None   # key into env/assets/parts/catalog.py CATALOG (meshes in env/assets/parts/meshes/)
    friction: float = 1.2     # sliding friction vs table/tray (mesh parts win contacts via geom priority)
    pocket: tuple | None = None  # fitted tray pocket: ("rect", hx, hy) | ("hex", across_flats) | ("round", r) (m)
    grasp: dict | None = None    # grasp metadata for the expert/coded baseline, see INDUSTRIAL_PARTS below

    @property
    def half_height(self) -> float:
        return self.size[2] if self.geom == "box" else self.size[1]


# Three target part types (one tray column each) + one distractor type that has no slot.
PART_TYPES = [
    PartType("red_cube", "box", (0.0125, 0.0125, 0.0125), (0.85, 0.1, 0.1, 1), 0.030),
    PartType("blue_cylinder", "cylinder", (0.0115, 0.014), (0.1, 0.25, 0.9, 1), 0.030),
    PartType("green_block", "box", (0.011, 0.011, 0.009), (0.1, 0.75, 0.2, 1), 0.020),
]
DISTRACTOR_TYPE = PartType("yellow_cylinder", "cylinder", (0.012, 0.012), (0.95, 0.85, 0.1, 1), 0.025)

# Realistic kitting hardware (env/assets/parts/README.md: dimensions from ISO standards, generated meshes).
# geom/size is the bounding primitive in the part's resting frame (origin = bounding-box centre, z up); it is
# carried as an invisible, non-colliding `<name>_geom` so env code that reads part sizes keeps working.
# grasp (all in the part frame, metres):
#   width       object width between the pads at the recommended grasp
#   close_axis  part-frame axis the gripper should close along ("x" | "y" | "any")
#   sym_deg     rotational symmetry about z of that grasp (180 = two options, 60 = hex flats, 0 = any yaw)
#   offset      part-frame xy of the grasp centre (the bolt is gripped on the shank, not at its bbox centre)
#   pad_z       height of the pad bottoms above the part's resting surface (keeps pads over the 4 mm pocket lips)
#   rest_z      body-origin height when resting on a flat surface (the bolt rests tilted ~5 deg on its head)
#   pocket_yaw  yaw (rad, tray frame) the part's x axis must have to drop into its pocket, modulo sym_deg
INDUSTRIAL_PARTS = [
    PartType("hex_bolt_m10x30", "box", (0.0182, 0.00925, 0.0080), (0.74, 0.76, 0.80, 1), 0.026,
             mesh="hex_bolt_m10x30", friction=0.45, pocket=("rect", 0.0215, 0.0110),
             grasp=dict(width=0.010, close_axis="y", sym_deg=180, offset=(-0.0025, 0.0), pad_z=0.005, rest_z=0.00676, pocket_yaw=0.0)),
    PartType("hex_nut_m16", "cylinder", (0.0120, 0.0074), (0.34, 0.34, 0.36, 1), 0.0333,
             mesh="hex_nut_m16", friction=0.35, pocket=("hex", 0.0260),
             grasp=dict(width=0.024, close_axis="x", sym_deg=60, offset=(0.0, 0.0), pad_z=0.006, rest_z=0.0074, pocket_yaw=0.0)),
    PartType("shaft_coupler_8mm", "cylinder", (0.0100, 0.0125), (0.86, 0.86, 0.88, 1), 0.017,
             mesh="shaft_coupler_8mm", friction=0.6, pocket=("round", 0.0118),
             grasp=dict(width=0.020, close_axis="any", sym_deg=0, offset=(0.0, 0.0), pad_z=0.011, rest_z=0.0125, pocket_yaw=0.0)),
]
INDUSTRIAL_DISTRACTOR = PartType("hex_nut_m12", "cylinder", (0.0090, 0.0054), (0.74, 0.76, 0.80, 1), 0.0159,
                                 mesh="hex_nut_m12", friction=0.45,
                                 grasp=dict(width=0.018, close_axis="x", sym_deg=60, offset=(0.0, 0.0), pad_z=0.004))

PART_SETS = {"blocks": (PART_TYPES, DISTRACTOR_TYPE), "industrial": (INDUSTRIAL_PARTS, INDUSTRIAL_DISTRACTOR)}

# ---- layout (metres, world frame; arm base at origin, arm faces +x, +y is the arm's left) ----
TABLE_TOP_Z = 0.0
SOURCE_CENTER = np.array([0.19, 0.10])       # parts spawn around here (left of the arm)
SOURCE_HALF = np.array([0.035, 0.04])         # nominal spawn box half-extent
TRAY_CENTER = np.array([0.19, -0.11])        # tray sits right of the arm
TRAY_ROWS, TRAY_COLS = 2, 3                  # rows along x, columns along y; column c <-> PART_TYPES[c]
CELL_PITCH = np.array([0.048, 0.048])        # cell centre spacing (x, y)
TRAY_FLOOR_T = 0.004                         # floor plate thickness
WALL_H = 0.010                               # divider height above the floor
WALL_T = 0.004                               # divider thickness
PARK_POS = np.array([0.6, 0.6, -0.5])        # where unused parts are parked (off-table, out of view)
FLOOR_Z = -0.75                              # floor below the table (dropped parts end up here)


def slot_offsets() -> np.ndarray:
    """(rows*cols, 2) slot centres relative to the tray centre. Index = row*cols + col."""
    out = []
    for r in range(TRAY_ROWS):
        for c in range(TRAY_COLS):
            x = (r - (TRAY_ROWS - 1) / 2) * CELL_PITCH[0]
            y = ((TRAY_COLS - 1) / 2 - c) * CELL_PITCH[1]   # col 0 nearest +y (closest to the source)
            out.append((x, y))
    return np.array(out)


def slot_type(index: int) -> int:
    return index % TRAY_COLS


def _add_tray(world: mujoco.MjsBody, part_types=PART_TYPES) -> None:
    tray = world.add_body(name="tray", pos=[TRAY_CENTER[0], TRAY_CENTER[1], TABLE_TOP_Z])
    hx = TRAY_ROWS * CELL_PITCH[0] / 2 + WALL_T / 2
    hy = TRAY_COLS * CELL_PITCH[1] / 2 + WALL_T / 2
    grey = [0.55, 0.55, 0.58, 1]
    tray.add_geom(name="tray_floor", type=mujoco.mjtGeom.mjGEOM_BOX, size=[hx, hy, TRAY_FLOOR_T / 2],
                  pos=[0, 0, TRAY_FLOOR_T / 2], rgba=grey, friction=[1.0, 0.01, 0.001])
    zc = TRAY_FLOOR_T + WALL_H / 2
    # walls along y (constant x): outer + inner dividers between rows
    for i in range(TRAY_ROWS + 1):
        x = -hx + WALL_T / 2 + i * CELL_PITCH[0]
        tray.add_geom(name=f"tray_wall_x{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[WALL_T / 2, hy, WALL_H / 2],
                      pos=[x, 0, zc], rgba=grey)
    for j in range(TRAY_COLS + 1):
        y = -hy + WALL_T / 2 + j * CELL_PITCH[1]
        tray.add_geom(name=f"tray_wall_y{j}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[hx, WALL_T / 2, WALL_H / 2],
                      pos=[0, y, zc], rgba=grey)
    # coloured slot markers (visual only) so cameras/humans can see the slot assignment
    for k, (sx, sy) in enumerate(slot_offsets()):
        pt = part_types[slot_type(k)]
        if pt.pocket is not None:
            _add_pocket(tray, k, pt.pocket, sx, sy, pt.grasp.get("pocket_yaw", 0.0) if pt.grasp else 0.0)
            continue
        rgba = list(pt.rgba[:3]) + [0.35]
        tray.add_geom(name=f"slot_marker{k}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.012, 0.012, 0.0005],
                      pos=[sx, sy, TRAY_FLOOR_T + 0.0005], rgba=rgba, contype=0, conaffinity=0, group=1)


POCKET_LIP_H = 0.004     # locating lip height: low enough that the finger pads clear it (pads stop >=5 mm up)
POCKET_LIP_T = 0.003


def _add_pocket(tray: mujoco.MjsBody, k: int, pocket: tuple, sx: float, sy: float, yaw: float) -> None:
    """A fitted pocket: a low locating lip that follows the part outline (+1.5 mm clearance), like the
    machined/thermoformed nests in a real kitting tray. Built from thin boxes (polygon sides), so it collides."""
    kind = pocket[0]
    if kind == "rect":
        hx, hy = pocket[1], pocket[2]
        sides = [((hx + POCKET_LIP_T / 2, 0), hy + POCKET_LIP_T, 0.0), ((-hx - POCKET_LIP_T / 2, 0), hy + POCKET_LIP_T, 0.0),
                 ((0, hy + POCKET_LIP_T / 2), hx + POCKET_LIP_T, np.pi / 2),
                 ((0, -hy - POCKET_LIP_T / 2), hx + POCKET_LIP_T, np.pi / 2)]
    else:
        n = 6 if kind == "hex" else 16
        apothem = pocket[1] / 2 if kind == "hex" else pocket[1]
        half_len = (apothem + POCKET_LIP_T) * np.tan(np.pi / n)
        # hex: flats normal to the pocket x axis (matches the nut mesh: flats normal to its x axis)
        sides = [(((apothem + POCKET_LIP_T / 2) * np.cos(a), (apothem + POCKET_LIP_T / 2) * np.sin(a)), half_len, a)
                 for a in (2 * np.pi * j / n for j in range(n))]
    c, s_ = np.cos(yaw), np.sin(yaw)
    for j, ((px, py), half_len, a) in enumerate(sides):
        x, y = sx + c * px - s_ * py, sy + s_ * px + c * py
        ang = a + yaw
        tray.add_geom(name=f"pocket{k}_{j}", type=mujoco.mjtGeom.mjGEOM_BOX,
                      size=[POCKET_LIP_T / 2, half_len, POCKET_LIP_H / 2],
                      pos=[x, y, TRAY_FLOOR_T + POCKET_LIP_H / 2], quat=[np.cos(ang / 2), 0, 0, np.sin(ang / 2)],
                      rgba=[0.16, 0.17, 0.2, 1], friction=[0.5, 0.01, 0.001])


def _add_part(world: mujoco.MjsBody, name: str, pt: PartType, pos, spec: mujoco.MjSpec | None = None) -> None:
    b = world.add_body(name=name, pos=list(pos))
    b.add_freejoint(name=f"{name}_free")
    if pt.mesh is not None:
        _add_mesh_part(spec, b, name, pt)
        return
    gtype = mujoco.mjtGeom.mjGEOM_BOX if pt.geom == "box" else mujoco.mjtGeom.mjGEOM_CYLINDER
    size = list(pt.size) + [0] * (3 - len(pt.size))
    b.add_geom(name=f"{name}_geom", type=gtype, size=size, rgba=list(pt.rgba), mass=pt.mass,
               friction=[1.2, 0.05, 0.002], condim=6, solref=[0.01, 1], solimp=[0.95, 0.99, 0.001, 0.5, 2])


_PART_CATALOG = None


def _part_catalog() -> dict:
    global _PART_CATALOG
    if _PART_CATALOG is None:
        import json
        _PART_CATALOG = json.loads((PARTS_DIR / "catalog.json").read_text())
    return _PART_CATALOG


def _add_mesh_part(spec: mujoco.MjSpec, b: mujoco.MjsBody, name: str, pt: PartType) -> None:
    """Mesh part: detailed visual mesh + convex collision pieces (each collides as its own hull) + an invisible
    primitive `<name>_geom` (the bounding box/cylinder env code reads sizes from). Mass is the catalogue mass,
    spread over the collision pieces by density, so the inertia follows the real shape."""
    from env.assets.parts.catalog import CATALOG, FINISHES
    cat = CATALOG[pt.mesh]
    mdir = PARTS_DIR / "meshes" / pt.mesh
    fin = FINISHES[cat.finish]
    mat = f"finish_{cat.finish}"
    if mat not in {m.name for m in spec.materials}:
        spec.add_material(name=mat, rgba=list(fin["rgba"]), specular=fin["specular"], shininess=fin["shininess"],
                          reflectance=fin["reflectance"])
    vol = _part_catalog()[pt.mesh]["volume_collision_cm3"] * 1e-6
    density = pt.mass / vol
    if spec.mesh(f"{pt.mesh}_vis") is None:
        spec.add_mesh(name=f"{pt.mesh}_vis", file=str(mdir / "visual.stl"))
        for j, f in enumerate(sorted(mdir.glob("col_*.stl"))):
            spec.add_mesh(name=f"{pt.mesh}_col{j}", file=str(f))
    n_col = len(list(mdir.glob("col_*.stl")))
    gtype = mujoco.mjtGeom.mjGEOM_BOX if pt.geom == "box" else mujoco.mjtGeom.mjGEOM_CYLINDER
    size = list(pt.size) + [0] * (3 - len(pt.size))
    b.add_geom(name=f"{name}_geom", type=gtype, size=size, rgba=[1, 0, 1, 0.3], contype=0, conaffinity=0,
               group=5, density=0)
    b.add_geom(name=f"{name}_visual", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{pt.mesh}_vis", material=mat,
               contype=0, conaffinity=0, group=1, density=0)
    for j in range(n_col):
        # priority 1: the part's (metal) friction wins against table/tray; the pads (priority 2) win on the grasp
        b.add_geom(name=f"{name}_col{j}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{pt.mesh}_col{j}",
                   density=density, group=3, rgba=[0.8, 0.3, 0.3, 0.5], priority=1,
                   friction=[pt.friction, 0.01, 0.0005], condim=6,
                   solref=[0.01, 1], solimp=[0.95, 0.99, 0.001, 0.5, 2])


def _add_gripper_pads(spec: mujoco.MjSpec) -> None:
    """Box pads on both jaws. The jaw meshes collide as convex hulls, which are poor at holding small parts,
    so the hull meshes of the jaws are excluded from part contact and these pads do the grasping."""
    grip = spec.body("gripper")
    jaw = spec.body("moving_jaw_so101_v1")
    pad_kw = dict(type=mujoco.mjtGeom.mjGEOM_BOX, rgba=[0.2, 0.2, 0.2, 1], friction=[1.5, 0.05, 0.002],
                  condim=4, solref=[0.01, 1], solimp=[0.95, 0.99, 0.001, 0.5, 2], group=3)
    # positions found by inspecting the jaw meshes (see env/README.md "gripper pads")
    grip.add_geom(name="fixed_pad", size=PAD_HALF, pos=FIXED_PAD_POS, quat=FIXED_PAD_QUAT, **pad_kw)
    jaw.add_geom(name="moving_pad", size=PAD_HALF, pos=MOVING_PAD_POS, quat=MOVING_PAD_QUAT, **pad_kw)
    # Jaw hull meshes: no contacts (their convex hulls fill the space between the fingers).
    for body in (grip, jaw):
        for g in body.geoms:
            if g.meshname in ("wrist_roll_follower_so101_v1", "moving_jaw_so101_v1") and g.contype:
                g.contype = 0
                g.conaffinity = 0


# Pad poses in their body frames. Derived from the jaw meshes' inner faces at qpos=0 (fixed jaw inner face
# z~0.2235 m, moving jaw inner face z~0.2435 m, both spanning x 0.345-0.397 m in the world at the zero pose).
PAD_HALF = [0.026, 0.008, 0.003]
FIXED_PAD_POS = [-0.01386, -0.0005, -0.07777]
FIXED_PAD_QUAT = [0.7069, -0.01721, 0.7069, 0.01721]
MOVING_PAD_POS = [-0.00802, -0.05437, 0.01953]
MOVING_PAD_QUAT = [0.48768, -0.51202, 0.51202, -0.48768]


LOWPOLY_DIR = ASSET_DIR / "assets_lowpoly"


def _use_lowpoly_visuals(spec: mujoco.MjSpec) -> None:
    """Point visual (non-colliding) geoms at decimated meshes (env/tools/decimate_meshes.py): ~3x faster CPU
    rendering. Collision geoms keep the original meshes."""
    if not LOWPOLY_DIR.exists():
        return
    names = {mesh.name: mesh for mesh in spec.meshes}
    for name, mesh in list(names.items()):
        if (LOWPOLY_DIR / mesh.file).exists():
            spec.add_mesh(name=name + "_lo", file=str(LOWPOLY_DIR / mesh.file), scale=mesh.scale)
    for g in spec.geoms:
        if g.type == mujoco.mjtGeom.mjGEOM_MESH and g.contype == 0 and g.conaffinity == 0 and g.meshname in names:
            g.meshname = g.meshname + "_lo"


def build_spec(with_distractor_body: bool = True, lowpoly_visuals: bool = True,
               part_set: str = "blocks") -> mujoco.MjSpec:
    """part_set: "blocks" (coloured primitives, default) | "industrial" (bolt / nut / coupler + M12 nut
    distractor, mesh parts and a tray with fitted pockets; see PART_SETS)."""
    if part_set not in PART_SETS:
        raise ValueError(f"unknown part_set {part_set!r}; expected one of {list(PART_SETS)}")
    part_types, distractor = PART_SETS[part_set]
    spec = mujoco.MjSpec.from_file(str(ROBOT_XML))
    if lowpoly_visuals:
        _use_lowpoly_visuals(spec)
    spec.option.timestep = 0.002
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.option.noslip_iterations = 3
    spec.visual.global_.offwidth = 640
    spec.visual.global_.offheight = 480
    spec.visual.headlight.ambient = [0.2, 0.2, 0.2]
    spec.visual.headlight.diffuse = [0.2, 0.2, 0.2]
    world = spec.worldbody

    world.add_light(name="key_light", pos=[0.3, 0.2, 1.2], dir=[-0.2, -0.15, -1], diffuse=[0.45, 0.45, 0.45],
                    castshadow=False)   # shadows cost ~2.5x render time on CPU (llvmpipe)
    world.add_light(name="fill_light", pos=[-0.3, -0.4, 1.0], dir=[0.3, 0.4, -1], diffuse=[0.25, 0.25, 0.25],
                    castshadow=False)
    world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.05], pos=[0, 0, FLOOR_Z],
                   rgba=[0.3, 0.3, 0.32, 1])
    world.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.45, 0.45, 0.02],
                   pos=[0.15, 0.0, TABLE_TOP_Z - 0.02], rgba=[0.62, 0.6, 0.56, 1], friction=[1.0, 0.01, 0.001])

    _add_tray(world, part_types)
    for pt in part_types:
        _add_part(world, pt.name, pt, PARK_POS, spec)
    if with_distractor_body:
        _add_part(world, "distractor", distractor, PARK_POS + np.array([0.1, 0, 0]), spec)

    # Overhead camera: fixed, looking straight down at the workspace.
    world.add_camera(name="overhead", pos=[0.19, 0.0, 0.42], quat=[0.7071068, 0, 0, -0.7071068], fovy=45)
    _add_gripper_pads(spec)
    if part_set == "industrial":
        for pad in ("fixed_pad", "moving_pad"):
            spec.geom(pad).priority = 2     # rubber pads set the grasp friction, not the metal part
    # Tool centre point between the finger pads. Frame: x = approach direction (out of the fingers),
    # z = closing direction (fixed jaw -> moving jaw). Same orientation as the model's "gripperframe" site.
    spec.body("gripper").add_site(name="tcp", pos=[-0.00138, 0.00011, -0.08177],
                                  quat=[0.7071068, 0, 0.7071068, 0], size=[0.004, 0, 0], group=4)
    # Wrist camera on the gripper body: 4 cm to the side of the jaws (like the SO-ARM100 side mount), ~9 cm
    # behind the fingertips, looking along the approach axis at the fingertips.
    spec.body("gripper").add_camera(name="wrist", pos=WRIST_CAM_POS, quat=WRIST_CAM_QUAT, fovy=75)
    return spec


WRIST_CAM_POS = [-0.00133, 0.04016, -0.00677]
WRIST_CAM_QUAT = [0.70714, -0.15016, -0.11804, -0.68079]


def build_model(part_set: str = "blocks") -> mujoco.MjModel:
    return build_spec(part_set=part_set).compile()
