"""Regenerates the README media in docs/img/ from the real env + scripted expert.

    python docs/img/render_readme_media.py      # from the repo root, ~30 s on CPU

Writes expert_rollout.gif (expert, nominal, seed 0), scene_success.png (its last frame) and
conditions.png (overhead camera at reset, seed 3, one tile per eval condition) and
industrial_parts.png (industrial part set, distractor condition, seed 3: close-up + overhead camera).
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


def label(img, text):
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, 8 + 7 * len(text), 16], fill=(0, 0, 0))
    dr.text((4, 2), text, fill=(255, 255, 255))
    return np.asarray(im)


def main():
    env = make_env("nominal", image_size=(180, 240))
    pol = ScriptedExpert(env)
    obs, info = env.reset(seed=0)
    pol.reset(0)
    m, d = env.unwrapped.model, env.unwrapped.data
    r = mujoco.Renderer(m, 360, 480)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.13, 0.05, 0.06]
    cam.distance, cam.azimuth, cam.elevation = 0.62, 212, -28

    def frame(suffix=""):
        r.update_scene(d, camera=cam)
        hero = label(r.render(), f"t = {info['sim_time']:4.1f} s   parts placed {info['parts_placed']}/3{suffix}")
        side = np.vstack([label(obs["overhead"], "overhead cam"), label(obs["wrist"], "wrist cam")])
        return np.hstack([hero, side])

    frames, k = [], 0
    while True:
        if k % 3 == 0:  # 30 Hz control -> 10 fps gif
            frames.append(frame())
        obs, _, term, trunc, info = env.step(pol.act(obs, info))
        k += 1
        if term or trunc:
            break
    last = frame("  SUCCESS" if info["success"] else "  FAIL")
    frames += [last] * 15
    imgs = [Image.fromarray(f).quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
            for f in frames]
    imgs[0].save(OUT / "expert_rollout.gif", save_all=True, append_images=imgs[1:], duration=100, loop=0)
    imageio.imwrite(OUT / "scene_success.png", last)

    tiles = []
    for c in CONDITIONS:
        o, _ = make_env(c, image_size=(240, 320)).reset(seed=3)
        tiles.append(label(o["overhead"], c))
    imageio.imwrite(OUT / "conditions.png", np.hstack(tiles))

    print(f"expert success={info['success']} frames={len(frames)}")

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
