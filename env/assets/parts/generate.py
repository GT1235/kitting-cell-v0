"""Parametric generator for the industrial kitting parts (no downloads, no third-party CAD licences).

Every part is built from published standard dimensions (ISO 4017 bolt, ISO 4032 nut, ISO 7089 washer,
DIN 625 / ISO 15 bearing, common catalogue sizes for the coupler, standoff and bracket) with manifold3d CSG.

For each part it writes, under meshes/<name>/:
  visual.stl      detailed mesh (chamfers, bores, set-screw holes) for rendering and for use outside MuJoCo
  col_XX.stl      convex pieces whose union approximates the part; MuJoCo collides each piece as its own
                  convex hull, so holes and concave corners stay physical (a decomposition by construction,
                  which is exact for these shapes, so CoACD isn't needed)
and catalog.json with volumes, masses and bounding boxes.

    python -m env.assets.parts.generate            # needs: pip install manifold3d trimesh

Frame of every mesh: metres, z up, origin at the centre of the part's bounding box in its resting pose.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import manifold3d as mf
import trimesh

from env.assets.parts.catalog import CATALOG, PartSpec

OUT = Path(__file__).parent / "meshes"
MM = 1e-3
SEG = 48                     # circle segments for visual meshes
COL_SEG = 24                 # circle segments for collision pieces


# ----------------------------------------------------------------------------------- primitives (millimetres)
def hex_prism(af: float, h: float, chamfer: bool = True) -> mf.Manifold:
    """Hexagon across-flats `af`, height h, base at z=0, flats normal to +-x. Optional 30 deg chamfer on both
    faces (the standard nut/bolt-head chamfer), made by intersecting with a double cone."""
    r_corner = af / np.sqrt(3)
    pts = [(r_corner * np.cos(np.pi / 6 + k * np.pi / 3), r_corner * np.sin(np.pi / 6 + k * np.pi / 3))
           for k in range(6)]
    p = mf.CrossSection([pts]).extrude(h)
    if chamfer:
        # bearing-face circle ~0.95 af; cone at 30 deg from the face
        r0 = 0.95 * af / 2
        rise = (r_corner - r0) * np.tan(np.radians(30)) * 1.6
        big = r0 + h / np.tan(np.radians(30))
        lower = mf.Manifold.cylinder(h, r0, r0 + h / np.tan(np.radians(30)), SEG)
        upper = mf.Manifold.cylinder(h, big, r0, SEG)
        p = p ^ lower ^ upper
        del rise
    return p


def cyl(r: float, h: float, seg: int = SEG) -> mf.Manifold:
    return mf.Manifold.cylinder(h, r, r, seg)


def box(x: float, y: float, z: float) -> mf.Manifold:
    return mf.Manifold.cube([x, y, z])


def ring_pieces(outer: mf.Manifold, r_in: float, n: int) -> list[mf.Manifold]:
    """Split a solid of revolution-ish shape with a central bore of radius r_in (axis = z) into n convex
    pieces: each piece is `outer` cut to a 360/n degree wedge and to the outside of the bore's polygon chord."""
    pieces = []
    r_chord = r_in / np.cos(np.pi / n)          # chord outside the true bore: pieces never intrude into it
    for k in range(n):
        a0, a1 = 2 * np.pi * k / n, 2 * np.pi * (k + 1) / n
        p = outer
        # keep the wedge between angles a0 and a1: two half-planes through the axis
        p = p.trim_by_plane([-np.sin(a0), np.cos(a0), 0], 0.0)
        p = p.trim_by_plane([np.sin(a1), -np.cos(a1), 0], 0.0)
        am = (a0 + a1) / 2
        p = p.trim_by_plane([np.cos(am), np.sin(am), 0], r_chord * np.cos(np.pi / n))
        if not p.is_empty():
            pieces.append(mf.Manifold.hull(p))
    return pieces


# ----------------------------------------------------------------------------------- parts
def hex_bolt(s: PartSpec):
    d, k, af, L = s.dims["d"], s.dims["k"], s.dims["s"], s.dims["l"]
    head = hex_prism(af, k)
    shank_v = cyl(d / 2, L).translate([0, 0, k])
    tip = cyl(d / 2, 0.8, SEG) ^ mf.Manifold.cylinder(0.8, d / 2, d / 2 - 0.8, SEG)
    visual = head + (shank_v - cyl(d / 2 + 1, 0.8).translate([0, 0, k + L - 0.8])) + tip.translate([0, 0, k + L - 0.8])
    # shallow thread grooves (visual only) along the threaded length b
    b = s.dims.get("b", L)
    pitch = s.dims["pitch"]
    z = k + L - b
    while z < k + L - 1.5:
        groove = cyl(d / 2 + 1, pitch * 0.35) - cyl(d / 2 - 0.35, pitch * 0.35)
        visual = visual - groove.translate([0, 0, z])
        z += pitch
    col = [mf.Manifold.hull(head), mf.Manifold.hull(cyl(d / 2, L, COL_SEG).translate([0, 0, k]))]
    # lying on the table: axis along +x (rotate z->x)
    return visual, col, "axis_x"


def hex_nut(s: PartSpec):
    af, m, d = s.dims["s"], s.dims["m"], s.dims["d"]
    outer = hex_prism(af, m)
    visual = outer - cyl(d / 2, m + 2).translate([0, 0, -1])
    visual = visual - mf.Manifold.cylinder(1.0, d / 2 + 0.8, d / 2, SEG).translate([0, 0, -0.001])
    visual = visual - mf.Manifold.cylinder(1.0, d / 2, d / 2 + 0.8, SEG).translate([0, 0, m - 0.999])
    col = ring_pieces(hex_prism(af, m), d / 2, 12)
    return visual, col, "upright"


def washer(s: PartSpec):
    d1, d2, h = s.dims["d1"], s.dims["d2"], s.dims["h"]
    visual = cyl(d2 / 2, h) - cyl(d1 / 2, h + 2).translate([0, 0, -1])
    col = ring_pieces(cyl(d2 / 2, h, COL_SEG), d1 / 2, 12)
    return visual, col, "upright"


def ball_bearing(s: PartSpec):
    D, dd, B = s.dims["D"], s.dims["d"], s.dims["B"]
    visual = cyl(D / 2, B) - cyl(dd / 2, B + 2).translate([0, 0, -1])
    # rubber-seal recess on both faces, between the rings (visual only)
    r_o, r_i = D / 2 - 1.6, dd / 2 + 1.9
    for z in (-0.01, B - 0.29):
        visual = visual - (cyl(r_o, 0.3) - cyl(r_i, 0.3)).translate([0, 0, z])
    col = ring_pieces(cyl(D / 2, B, COL_SEG), dd / 2, 12)
    return visual, col, "upright"


def shaft_coupler(s: PartSpec):
    D, L, bore, screw = s.dims["D"], s.dims["L"], s.dims["bore"], s.dims["screw"]
    visual = cyl(D / 2, L) - cyl(bore / 2, L + 2).translate([0, 0, -1])
    for z in (L * 0.2, L * 0.8):   # two radial set-screw holes
        visual = visual - cyl(screw / 2, D, 24).rotate([0, 90, 0]).translate([0, 0, z])
    col = ring_pieces(cyl(D / 2, L, COL_SEG), bore / 2, 12)
    return visual, col, "upright"


def hex_standoff(s: PartSpec):
    af, L, thread = s.dims["s"], s.dims["l"], s.dims["thread"]
    outer = hex_prism(af, L, chamfer=False)
    visual = outer - cyl(thread / 2, L + 2).translate([0, 0, -1])
    col = ring_pieces(outer, thread / 2, 12)
    return visual, col, "upright"


def l_bracket(s: PartSpec):
    a, b, w, t, hole = s.dims["a"], s.dims["b"], s.dims["w"], s.dims["t"], s.dims["hole"]
    base = box(a, w, t)                                     # flange on the table, along +x
    up = box(t, w, b)                                       # vertical flange at x=0
    visual = base + up
    visual = visual - cyl(hole / 2, t + 2, 24).translate([a * 0.62, w / 2, -1])
    visual = visual - cyl(hole / 2, t + 2, 24).rotate([0, 90, 0]).translate([-1, w / 2, b * 0.62])
    col = [mf.Manifold.hull(base), mf.Manifold.hull(up)]
    return visual, col, "upright"


BUILDERS = {"hex_bolt": hex_bolt, "hex_nut": hex_nut, "washer": washer, "ball_bearing": ball_bearing,
            "shaft_coupler": shaft_coupler, "hex_standoff": hex_standoff, "l_bracket": l_bracket}


# ----------------------------------------------------------------------------------- export
def _to_trimesh(m: mf.Manifold) -> trimesh.Trimesh:
    mesh = m.to_mesh()
    return trimesh.Trimesh(vertices=np.asarray(mesh.vert_properties)[:, :3], faces=np.asarray(mesh.tri_verts),
                           process=True)


def build(spec: PartSpec):
    visual, col, pose = BUILDERS[spec.builder](spec)
    tv = _to_trimesh(visual)
    tc = [_to_trimesh(c) for c in col]
    T = np.eye(4)
    if pose == "axis_x":   # rotate so the part's z axis lies along +x (lying on its side)
        T[:3, :3] = trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0])[:3, :3]
    for t in [tv] + tc:
        t.apply_transform(T)
    lo, hi = tv.bounds
    centre = (lo + hi) / 2
    for t in [tv] + tc:
        t.apply_translation(-centre)
        t.apply_scale(MM)
    return tv, tc


def main():
    OUT.mkdir(exist_ok=True)
    meta = {}
    for name, spec in CATALOG.items():
        tv, tc = build(spec)
        d = OUT / name
        d.mkdir(exist_ok=True)
        for old in d.glob("*.stl"):
            old.unlink()
        tv.export(d / "visual.stl")
        for i, c in enumerate(tc):
            assert c.is_convex, f"{name} piece {i} not convex"
            c.export(d / f"col_{i:02d}.stl")
        vol_vis = float(tv.volume)
        vol_col = float(sum(c.volume for c in tc))
        meta[name] = {
            "standard": spec.standard, "material": spec.material, "density": spec.density,
            "bbox_m": [round(float(x), 5) for x in tv.extents],
            "volume_visual_cm3": round(vol_vis * 1e6, 3), "volume_collision_cm3": round(vol_col * 1e6, 3),
            "mass_g": round(vol_vis * spec.density * 1e3, 2), "ref_mass_g": spec.ref_mass_g,
            "n_collision_pieces": len(tc), "visual_faces": len(tv.faces),
        }
        print(f"{name:16s} bbox(mm)={np.round(tv.extents * 1e3, 1)}  mass={meta[name]['mass_g']:6.2f} g "
              f"(ref {spec.ref_mass_g} g)  collision pieces={len(tc)}  "
              f"collision/visual volume={vol_col / vol_vis:.3f}")
    (Path(__file__).parent / "catalog.json").write_text(json.dumps(meta, indent=1) + "\n")


if __name__ == "__main__":
    main()
