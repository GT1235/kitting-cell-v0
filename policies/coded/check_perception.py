"""Offline perception check: compares the coded baseline's estimates with sim ground truth.

Ground truth (info["parts"], the env's slot positions) is used here only to *score* perception, never by the
policy. Prints position / yaw / tray errors per condition, with and without camera self-calibration.

    python -m policies.coded.check_perception --episodes 10
"""
from __future__ import annotations

import argparse

import numpy as np

from env import CONDITIONS, make_env
from env import scene as S

from .camera import ArmRenderer, Calibration, DepthSensor, self_calibrate
from .perception import Perception


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--seed", type=int, default=500)
    ap.add_argument("--conditions", nargs="+", default=CONDITIONS, choices=CONDITIONS)
    a = ap.parse_args(argv)

    model = S.build_model()
    nominal = Calibration(model)
    arm = ArmRenderer(model, (nominal.H, nominal.W))
    print(f"{'condition':16s} {'calib':8s} {'pos err mean/max (mm)':>22s} {'yaw err max':>12s} "
          f"{'tray err max':>13s} {'missed':>7s} {'occluded':>9s}")
    for cond in a.conditions:
        env = make_env(cond)
        depth_sensor = DepthSensor(env)
        stats = {"nominal": ([], [], [], 0, 0), "selfcal": ([], [], [], 0, 0)}
        for ep in range(a.episodes):
            obs, info = env.reset(seed=a.seed + ep)
            depth = depth_sensor.read()
            selfcal, _ = self_calibrate(nominal, depth, arm.depth(obs["state"]))
            true_tray = env.unwrapped.slot_positions.mean(0)[:2]
            for name, cal in (("nominal", nominal), ("selfcal", selfcal)):
                pos, yaw, tray, miss, occ = stats[name]
                sc = Perception(cal)(obs["overhead"], depth)
                tray.append(np.linalg.norm(sc.tray_center - true_tray) if sc.tray_center is not None else np.inf)
                for p in info["parts"]:
                    if p["is_distractor"]:
                        continue
                    po = sc.parts.get(p["type"])
                    if po is None:
                        miss += 1
                        continue
                    occ += po.occluded
                    pos.append(np.linalg.norm(po.pos - p["pos"]))
                    if p["type"] != "blue_cylinder":
                        q = p["quat"]
                        d = (po.yaw - 2 * np.arctan2(q[3], q[0])) % (np.pi / 2)
                        yaw.append(min(d, np.pi / 2 - d))
                stats[name] = (pos, yaw, tray, miss, occ)
        for name, (pos, yaw, tray, miss, occ) in stats.items():
            pos = np.array(pos) * 1000
            print(f"{cond:16s} {name:8s} {pos.mean():10.1f} / {pos.max():6.1f}      "
                  f"{np.rad2deg(max(yaw)):8.1f} deg {max(tray) * 1000:9.1f} mm {miss:7d} {occ:9d}")
        depth_sensor.close()
        env.close()
    arm.close()


if __name__ == "__main__":
    main()
