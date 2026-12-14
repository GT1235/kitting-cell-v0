"""Write low-poly copies of the SO-101 visual meshes (rendering speed on CPU-only machines).

    python -m env.tools.decimate_meshes

Collision is unaffected (MuJoCo collides with convex hulls of the original meshes).
"""
from pathlib import Path

import fast_simplification
import numpy as np
import trimesh

SRC = Path(__file__).resolve().parents[1] / "assets" / "so101" / "assets"
DST = SRC.parent / "assets_lowpoly"
TARGET_FACES = 2500


def main():
    DST.mkdir(exist_ok=True)
    for f in sorted(SRC.glob("*.stl")):
        m = trimesh.load(f)
        n = len(m.faces)
        if n > TARGET_FACES:
            v, fc = fast_simplification.simplify(np.asarray(m.vertices, np.float32), np.asarray(m.faces),
                                                 target_reduction=1 - TARGET_FACES / n)
            m = trimesh.Trimesh(v, fc)
        m.export(DST / f.name)
        print(f"{f.name}: {n} -> {len(m.faces)} faces")


if __name__ == "__main__":
    main()
