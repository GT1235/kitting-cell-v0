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
REDUCTION = 0.5          # >0.5 visibly mangles the SO-101 parts (see docs/WHAT_BROKE.md)
MAX_VOLUME_ERR = 0.02    # keep the original mesh if simplification changes the volume more than this


def main():
    DST.mkdir(exist_ok=True)
    for f in sorted(SRC.glob("*.stl")):
        m = trimesh.load(f)
        n = len(m.faces)
        if n > 4000:
            v, fc = fast_simplification.simplify(np.asarray(m.vertices, np.float32), np.asarray(m.faces),
                                                 target_reduction=REDUCTION)
            mm = trimesh.Trimesh(v, fc)
            if m.is_volume and abs(mm.volume / m.volume - 1) <= MAX_VOLUME_ERR:
                m = mm
        m.export(DST / f.name)
        print(f"{f.name}: {n} -> {len(m.faces)} faces")


if __name__ == "__main__":
    main()
