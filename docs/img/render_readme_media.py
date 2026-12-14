"""Regenerates the README media in docs/img/ from the real env + scripted expert.

    python docs/img/render_readme_media.py      # from the repo root, ~1-2 min on CPU

Writes
- expert_rollout.gif, scene_success.png: scripted expert, industrial part set, nominal, INDUSTRIAL_SEED
  (a seed where the expert kits all three parts; it is not yet tuned for this set)
- blocks_success.png: last frame of the expert on the coloured-block set (nominal, seed 0), the set the
  current results use
- conditions.png: overhead camera at reset, industrial set, seed 3, one tile per dev condition
- industrial_parts.png: industrial set, distractor condition, seed 3: close-up + overhead camera
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from env import CONDITIONS, make_env  # noqa: E402  (import env first: it picks the GL backend)
from expert import ScriptedExpert  # noqa: E402
import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

OUT = Path(__file__).resolve().parent
INDUSTRIAL_SEED = 2


def label(img, text):
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, 8 + 7 * len(text), 16], fill=(0, 0, 0))
    dr.text((4, 2), text, fill=(255, 255, 255))
    return np.asarray(im)


def rollout(part_set, seed, gif_path=None):
    """Runs the expert for one episode; returns (last frame, success). Writes a 10 fps gif if gif_path."""
    env = make_env("nominal", image_size=(180, 240), part_set=part_set)
    pol = ScriptedExpert(env)
    obs, info = env.reset(seed=seed)
    pol.reset(seed)
    m, d = env.unwrapped.model, env.unwrapped.data
    r = mujoco.Renderer(m, 360, 480)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.13, 0.05, 0.06]
    cam.distance, cam.azimuth, cam.elevation = 0.62, 212, -28

    def frame(suffix=""):
        r.update_scene(d, camera=cam)
        hero = label(r.render(), f"{part_set} parts   t = {info['sim_time']:4.1f} s   placed {info['parts_placed']}/3{suffix}")
        side = np.vstack([label(obs["overhead"], "overhead cam"), label(obs["wrist"], "wrist cam")])
        return np.hstack([hero, side])

    frames, k = [], 0
    while True:
        if gif_path and k % 3 == 0:  # 30 Hz control -> 10 fps gif
            frames.append(frame())
        obs, _, term, trunc, info = env.step(pol.act(obs, info))
        k += 1
        if term or trunc:
            break
    last = frame("  SUCCESS" if info["success"] else "  FAIL")
    if gif_path:
        frames += [last] * 15
        imgs = [Image.fromarray(f).quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
                for f in frames]
        imgs[0].save(gif_path, save_all=True, append_images=imgs[1:], duration=100, loop=0)
    return last, bool(info["success"])


def main():
    last, ok = rollout("industrial", INDUSTRIAL_SEED, OUT / "expert_rollout.gif")
    imageio.imwrite(OUT / "scene_success.png", last)
    print(f"industrial seed {INDUSTRIAL_SEED}: success={ok}")
    last, ok = rollout("blocks", 0)
    imageio.imwrite(OUT / "blocks_success.png", last)
    print(f"blocks seed 0: success={ok}")

    tiles = []
    for c in CONDITIONS:
        o, _ = make_env(c, image_size=(240, 320), part_set="industrial").reset(seed=3)
        tiles.append(label(o["overhead"], c))
    imageio.imwrite(OUT / "conditions.png", np.hstack(tiles))

    ienv = make_env("distractor", image_size=(360, 480), part_set="industrial")
    iobs, iinfo = ienv.reset(seed=3)
    r = mujoco.Renderer(ienv.unwrapped.model, 360, 480)
    pts = np.array([p["pos"] for p in iinfo["parts"]] + [s["pos"] for s in iinfo["slots"]])
    cam = mujoco.MjvCamera()
    cam.lookat[:] = pts.mean(0)
    cam.distance, cam.azimuth, cam.elevation = 0.32, 200, -50
    r.update_scene(ienv.unwrapped.data, camera=cam)
    imageio.imwrite(OUT / "industrial_parts.png", np.hstack([
        label(r.render(), "industrial part set (distractor: M12 nut)"), label(iobs["overhead"], "overhead cam")]))
    print(f"wrote media to {OUT}")


if __name__ == "__main__":
    main()
