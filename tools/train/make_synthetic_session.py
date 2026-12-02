#!/usr/bin/env python3
"""Writes a synthetic training session (session.json + step_<id>.bin + step_<id>.json, the format of
runtime/src/train/trainer.h) for testing train_face.py. The images encode the labels: a dark "mouth" whose height is
jawOpen, a bright spot whose size and position follow mouthSmileLeft, and a bright "tongue" blob for tongueOut, with
random jitter and noise.

    python make_synthetic_session.py <out dir> [--fps 30] [--size 128] [--repeat 1]

Uses torch for the images if it is available (fast), else plain Python (slow; use a small --fps).
"""

import argparse
import json
import math
import os
import random
import struct
import time

SHAPES = [
    "cheekPuffLeft", "cheekPuffRight", "cheekSuckLeft", "cheekSuckRight", "jawOpen",
    "jawForward", "jawLeft", "jawRight", "noseSneerLeft", "noseSneerRight",
    "mouthFunnel", "mouthPucker", "mouthLeft", "mouthRight", "mouthRollUpper",
    "mouthRollLower", "mouthShrugUpper", "mouthShrugLower", "mouthClose", "mouthSmileLeft",
    "mouthSmileRight", "mouthFrownLeft", "mouthFrownRight", "mouthDimpleLeft", "mouthDimpleRight",
    "mouthUpperUpLeft", "mouthUpperUpRight", "mouthLowerDownLeft", "mouthLowerDownRight", "mouthPressLeft",
    "mouthPressRight", "mouthStretchLeft", "mouthStretchRight", "tongueOut", "tongueUp",
    "tongueDown", "tongueLeft", "tongueRight", "tongueRoll", "tongueBendDown",
    "tongueCurlUp", "tongueSquish", "tongueFlat", "tongueTwistLeft", "tongueTwistRight",
]

ROUTINE = {
    "name": "synthetic", "prep_s": 2.5, "relax_s": 1.0, "ramp_s": 1.2, "release_s": 1.2,
    "steps": [
        {"id": "neutral", "label": "Neutral", "instruction": "Relax", "targets": {}, "hold_s": 2.0,
         "group": "Neutral"},
        {"id": "jaw_open", "label": "Jaw open", "instruction": "Open your jaw", "targets": {"jawOpen": 1.0},
         "hold_s": 2.0, "group": "Jaw"},
        {"id": "smile_left", "label": "Smile left", "instruction": "Smile left",
         "targets": {"mouthSmileLeft": 0.8}, "hold_s": 2.0, "group": "Mouth"},
        {"id": "tongue_out", "label": "Tongue out", "instruction": "Stick your tongue out",
         "targets": {"tongueOut": 1.0, "jawOpen": 0.4}, "hold_s": 2.0, "group": "Tongue"},
    ],
}


def label_at(r, step, t):
    if t < r["relax_s"]:
        return 0.0
    t -= r["relax_s"]
    if t < r["ramp_s"]:
        return t / r["ramp_s"]
    t -= r["ramp_s"]
    if t < step["hold_s"]:
        return 1.0
    t -= step["hold_s"]
    if t < r["release_s"]:
        return 1.0 - t / r["release_s"]
    return None


def blobs(values, size, rng):
    """[(cx, cy, rx, ry, value)] of the image for a label vector, in pixels of a size x size image."""
    k = size / 128.0
    dx, dy = rng.uniform(-3, 3) * k, rng.uniform(-3, 3) * k
    jaw = values.get("jawOpen", 0.0)
    smile = values.get("mouthSmileLeft", 0.0)
    tongue = values.get("tongueOut", 0.0)
    out = [(64 * k + dx, 85 * k + dy, 22 * k, (3 + 22 * jaw) * k, 25)]
    out.append(((40 - 14 * smile) * k + dx, (72 - 10 * smile) * k + dy, (5 + 9 * smile) * k, (5 + 9 * smile) * k,
                215))
    if tongue > 0.02:
        out.append((64 * k + dx, (88 + 12 * tongue) * k + dy, (4 + 12 * tongue) * k, (3 + 10 * tongue) * k, 190))
    return out


def image_torch(values, size, rng, torch):
    ys = torch.arange(size, dtype=torch.float32).view(-1, 1)
    xs = torch.arange(size, dtype=torch.float32).view(1, -1)
    img = 90 + 40 * xs / size + 20 * ys / size + rng.uniform(-15, 15)
    img = img.expand(size, size).clone()
    for cx, cy, rx, ry, v in blobs(values, size, rng):
        d = ((xs - cx) / rx) ** 2 + ((ys - cy) / ry) ** 2
        a = torch.clamp(1.5 - d, 0, 1)   # soft edge
        img = img * (1 - a) + v * a
    img = img + torch.randn(size, size) * 6
    return bytes(img.clamp(0, 255).round().to(torch.uint8).flatten().tolist())


def image_python(values, size, rng):
    shift = rng.uniform(-15, 15)
    bl = blobs(values, size, rng)
    px = bytearray(size * size)
    for y in range(size):
        for x in range(size):
            v = 90 + 40 * x / size + 20 * y / size + shift
            for cx, cy, rx, ry, bv in bl:
                d = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2
                a = min(1.0, max(0.0, 1.5 - d))
                v = v * (1 - a) + bv * a
            px[y * size + x] = int(min(255, max(0, v + rng.gauss(0, 6))))
    return bytes(px)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--fps", type=float, default=30)
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--repeat", type=int, default=1, help="record each step this many times into its file")
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()
    try:
        import torch
        torch.manual_seed(args.seed)
    except ImportError:
        torch = None
    rng = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)
    now = time.time()
    with open(os.path.join(args.out, "session.json"), "w") as f:
        json.dump({"name": os.path.basename(os.path.abspath(args.out)), "created": int(now), "routine": ROUTINE,
                   "shapes": SHAPES, "image": {"width": args.size, "height": args.size}}, f, indent=2)
    r = ROUTINE
    total = 0
    for step in r["steps"]:
        duration = r["relax_s"] + r["ramp_s"] + step["hold_s"] + r["release_s"]
        n = int(duration * args.fps)
        data = bytearray(b"BBLTRN01" + struct.pack("<II", args.size, args.size))
        count = 0
        for rep in range(args.repeat):
            for i in range(n):
                t = i / args.fps
                lab = label_at(r, step, t)
                if lab is None:
                    continue
                values = {s: lab * v for s, v in step["targets"].items()}
                label = [values.get(s, 0.0) for s in SHAPES]
                base = [float("nan")] * len(SHAPES)
                data += struct.pack("<Q", int((now + rep * 10 + t) * 1e9))
                data += struct.pack("<45f", *label) + struct.pack("<45f", *base)
                data += image_torch(values, args.size, rng, torch) if torch else image_python(values, args.size, rng)
                count += 1
        with open(os.path.join(args.out, "step_%s.bin" % step["id"]), "wb") as f:
            f.write(data)
        with open(os.path.join(args.out, "step_%s.json" % step["id"]), "w") as f:
            json.dump({"id": step["id"], "samples": count, "recorded_at": int(now), "duration_s": duration,
                       "base": False, "quality": 0.0}, f)
        total += count
    print("wrote %d samples in %d steps to %s" % (total, len(r["steps"]), args.out))


if __name__ == "__main__":
    main()
