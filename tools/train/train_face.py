#!/usr/bin/env python3
"""Trains a personal face model from a recorded training session (see runtime/src/train/trainer.h).

    python train_face.py --session <session dir> --out <session dir>/model [--epochs N] [--threads N]

Reads <session>/session.json and every step_<id>.bin, trains a small CNN (grayscale image -> the shapes the routine
covers) and writes
    <out>/personal.onnx         input [1, 1, H, W] float32 = pixel / 255, output [1, K] (raw, clamp01 in the runtime)
    <out>/personal.json         the model description for the face pipeline's custom-model mode
    <out>/reference.json        a few held-out images (reference_inputs.bin) with the torch outputs, so the ONNX file
    <out>/reference_inputs.bin  can be checked against an ONNX runtime
Progress goes to stdout as one JSON object per line (start / epoch / done / error). Needs only torch (numpy is not
used); the ONNX file is written by onnx_writer.py.
"""

import argparse
import glob
import json
import math
import os
import random
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import onnx_writer  # noqa: E402

MAGIC = b"BBLTRN01"
HEADER_SIZE = 16
SHAPE_COUNT = 45


class TrainError(Exception):
    pass


def emit(**event):
    sys.stdout.write(json.dumps(event) + "\n")
    sys.stdout.flush()


def log(msg):
    sys.stderr.write(msg + "\n")
    sys.stderr.flush()


# ---- Session ----------------------------------------------------------------------------------------------------

def step_targets(step):
    """The targets of a routine step as {shape: value} (a JSON object, or a list of {"shape", "value"})."""
    t = step.get("targets", {})
    if isinstance(t, dict):
        return {str(k): float(v) for k, v in t.items()}
    if isinstance(t, list):
        out = {}
        for e in t:
            if isinstance(e, dict) and "shape" in e:
                out[str(e["shape"])] = float(e.get("value", 1.0))
            elif isinstance(e, (list, tuple)) and len(e) == 2:
                out[str(e[0])] = float(e[1])
        return out
    raise TrainError("step %r: bad \"targets\"" % step.get("id"))


def read_session(session_dir):
    path = os.path.join(session_dir, "session.json")
    if not os.path.isfile(path):
        raise TrainError("no session.json in %s" % session_dir)
    try:
        with open(path, "r", encoding="utf-8") as f:
            s = json.load(f)
    except ValueError as e:
        raise TrainError("session.json is not valid JSON: %s" % e)
    shapes = s.get("shapes")
    if not isinstance(shapes, list) or len(shapes) != SHAPE_COUNT or not all(isinstance(x, str) for x in shapes):
        raise TrainError("session.json: \"shapes\" must list the %d label names" % SHAPE_COUNT)
    image = s.get("image", {})
    width, height = int(image.get("width", 0)), int(image.get("height", 0))
    if width <= 0 or height <= 0:
        raise TrainError("session.json: bad \"image\" size")
    routine = s.get("routine")
    if not isinstance(routine, dict) or not isinstance(routine.get("steps"), list):
        raise TrainError("session.json: no \"routine\" with \"steps\"")
    covered = set()
    for step in routine["steps"]:
        for shape, v in step_targets(step).items():
            if v != 0:
                if shape not in shapes:
                    raise TrainError("routine step %r targets an unknown shape %r" % (step.get("id"), shape))
                covered.add(shape)
    outputs = [name for name in shapes if name in covered]   # The session's order.
    if not outputs:
        raise TrainError("the routine covers no shapes (every target is 0)")
    return {"shapes": shapes, "width": width, "height": height, "outputs": outputs,
            "columns": [shapes.index(n) for n in outputs]}


def read_step(path, width, height, columns, stride):
    """Returns (images uint8 [n, h, w], labels float32 [n, K]) of one step file, every `stride`-th sample."""
    import torch
    with open(path, "rb") as f:
        data = f.read()
    name = os.path.basename(path)
    if len(data) < HEADER_SIZE or data[:8] != MAGIC:
        raise TrainError("%s: not a training sample file (bad magic)" % name)
    w, h = struct.unpack("<II", data[8:16])
    if (w, h) != (width, height):
        raise TrainError("%s: images are %dx%d, session.json says %dx%d" % (name, w, h, width, height))
    record = 8 + 4 * SHAPE_COUNT * 2 + w * h
    body = len(data) - HEADER_SIZE
    if body % record:
        raise TrainError("%s: size %d is not a whole number of %d-byte samples" % (name, len(data), record))
    n = body // record
    if n == 0:
        return None
    raw = torch.frombuffer(bytearray(data[HEADER_SIZE:]), dtype=torch.uint8).view(n, record)
    del data
    raw = raw[::stride]
    labels = raw[:, 8:8 + 4 * SHAPE_COUNT].contiguous().view(torch.float32)
    if sys.byteorder != "little":
        raise TrainError("big-endian hosts are not supported")
    labels = torch.nan_to_num(labels[:, columns], nan=0.0).clamp(0, 1).contiguous()
    images = raw[:, 8 + 8 * SHAPE_COUNT:].contiguous().view(-1, h, w).clone()
    return images, labels


def load_samples(session_dir, sess, max_samples):
    import torch
    files = sorted(glob.glob(os.path.join(session_dir, "step_*.bin")))
    if not files:
        raise TrainError("no recorded steps (step_*.bin) in %s" % session_dir)
    w, h = sess["width"], sess["height"]
    record = 8 + 8 * SHAPE_COUNT + w * h
    total = 0
    for p in files:
        size = os.path.getsize(p)
        total += max(0, size - HEADER_SIZE) // record
    stride = max(1, math.ceil(total / max_samples)) if max_samples > 0 else 1
    # One preallocated tensor for all images (no second copy when joining the steps).
    images = torch.empty(sum(math.ceil(max(0, os.path.getsize(p) - HEADER_SIZE) // record / stride) for p in files),
                         h, w, dtype=torch.uint8)
    labels, counts, steps, n = [], [], [], 0
    for p in files:
        r = read_step(p, w, h, sess["columns"], stride)
        if r is None:
            log("%s: no samples, skipped" % os.path.basename(p))
            continue
        images[n:n + r[0].shape[0]] = r[0]
        n += r[0].shape[0]
        labels.append(r[1])
        counts.append(r[0].shape[0])
        steps.append(os.path.basename(p)[5:-4])
    if n == 0:
        raise TrainError("the session has no samples")
    return images[:n], torch.cat(labels), counts, steps, stride


def split(counts, val_fraction, seed):
    """Per step, holds out contiguous chunks (about val_fraction of the samples) for validation."""
    rng = random.Random(seed)
    train_idx, val_idx, offset = [], [], 0
    chunks = 20
    for n in counts:
        idx = list(range(offset, offset + n))
        offset += n
        if n < 40 or val_fraction <= 0:
            train_idx += idx
            continue
        # Split the step into `chunks` contiguous pieces and hold out enough of them for val_fraction; a margin of
        # a few frames around a held-out piece is dropped so neighbouring (near identical) frames do not leak.
        bounds = [round(i * n / chunks) for i in range(chunks + 1)]
        held = set(rng.sample(range(chunks), max(1, round(chunks * val_fraction))))
        margin = max(1, n // 100)
        for c in range(chunks):
            a, b = bounds[c], bounds[c + 1]
            if c in held:
                val_idx += idx[a:b]
            else:
                lo = a + (margin if c - 1 in held else 0)
                hi = b - (margin if c + 1 in held else 0)
                train_idx += idx[lo:hi]
    return train_idx, val_idx


# ---- Model -------------------------------------------------------------------------------------------------------

# (out channels, stride) of each 3x3 conv block.
BLOCKS = [(16, 2), (32, 2), (48, 2), (64, 2), (96, 2), (96, 1)]


def build_model(k):
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            layers, c = [], 1
            for out, stride in BLOCKS:
                layers += [nn.Conv2d(c, out, 3, stride, 1, bias=False), nn.BatchNorm2d(out), nn.ReLU(inplace=True)]
                c = out
            self.features = nn.Sequential(*layers)
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.drop = nn.Dropout(0.1)
            self.head = nn.Linear(c, k)

        def forward(self, x):
            x = self.pool(self.features(x)).flatten(1)
            return self.head(self.drop(x))

    return Net()


def folded_layers(model):
    """[(weight, bias, stride)] of every conv with its BatchNorm folded in (eval statistics)."""
    import torch
    import torch.nn as nn
    out, mods = [], list(model.features)
    for i, m in enumerate(mods):
        if isinstance(m, nn.Conv2d):
            bn = mods[i + 1]
            scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            w = m.weight * scale.view(-1, 1, 1, 1)
            b = bn.bias - bn.running_mean * scale
            if m.bias is not None:
                b = b + m.bias * scale
            out.append((w.detach().float().contiguous(), b.detach().float().contiguous(), m.stride[0]))
    return out


def folded_forward(layers, head, x):
    """The exported graph, in torch (checks the BatchNorm folding)."""
    import torch.nn.functional as F
    for w, b, s in layers:
        x = F.relu(F.conv2d(x, w, b, stride=s, padding=1))
    x = x.mean(dim=(2, 3))
    return F.linear(x, head.weight, head.bias)


def tensor_bytes(t):
    import array
    a = array.array("f", t.detach().float().contiguous().flatten().tolist())
    return a.tobytes()


def export_onnx(model, width, height, k, path):
    layers = folded_layers(model)
    g = onnx_writer.Graph("personal_face")
    g.input("input", [1, 1, height, width])
    x = "input"
    for i, (w, b, s) in enumerate(layers):
        wn = g.initializer("conv%d.weight" % i, list(w.shape), onnx_writer.FLOAT, tensor_bytes(w))
        bn = g.initializer("conv%d.bias" % i, list(b.shape), onnx_writer.FLOAT, tensor_bytes(b))
        c = g.node("Conv", [x, wn, bn], ["conv%d" % i], kernel_shape=[3, 3], pads=[1, 1, 1, 1],
                   strides=[s, s], dilations=[1, 1], group=1)
        x = g.node("Relu", [c], ["relu%d" % i])
    x = g.node("GlobalAveragePool", [x], ["pool"])
    x = g.node("Flatten", [x], ["flat"], axis=1)
    hw = g.initializer("head.weight", [k, model.head.in_features], onnx_writer.FLOAT, tensor_bytes(model.head.weight))
    hb = g.initializer("head.bias", [k], onnx_writer.FLOAT, tensor_bytes(model.head.bias))
    g.node("Gemm", [x, hw, hb], ["output"], transB=1, alpha=1.0, beta=1.0)
    g.output("output", [1, k])
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(g.model_bytes(doc="Babble personal face model"))
    os.replace(tmp, path)
    return layers


# ---- Training ----------------------------------------------------------------------------------------------------

def augment(x, gen):
    """Random shift (+-6 px), scale (+-6 %), small rotation, brightness / contrast, blur and noise; x in 0..1."""
    import torch
    import torch.nn.functional as F
    b, _, h, w = x.shape

    def u(lo, hi):
        return torch.rand(b, generator=gen) * (hi - lo) + lo

    s = u(0.94, 1.06)
    a = u(-0.05, 0.05)   # radians, about +-3 degrees
    theta = torch.zeros(b, 2, 3)
    theta[:, 0, 0] = s * torch.cos(a)
    theta[:, 0, 1] = -s * torch.sin(a)
    theta[:, 1, 0] = s * torch.sin(a)
    theta[:, 1, 1] = s * torch.cos(a)
    theta[:, 0, 2] = u(-6, 6) * 2 / w
    theta[:, 1, 2] = u(-6, 6) * 2 / h
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - mean) * u(0.75, 1.25).view(b, 1, 1, 1) + mean + u(-0.1, 0.1).view(b, 1, 1, 1)
    blur = (torch.rand(b, generator=gen) < 0.3).float().view(b, 1, 1, 1)
    x = blur * F.avg_pool2d(x, 3, 1, 1, count_include_pad=False) + (1 - blur) * x
    x = x + torch.randn(x.shape, generator=gen) * u(0, 0.03).view(b, 1, 1, 1)
    return x.clamp_(0, 1)


def batches(idx, batch_size, images, labels_all):
    import torch
    for i in range(0, len(idx), batch_size):
        sel = torch.tensor(idx[i:i + batch_size], dtype=torch.long)
        yield images[sel].unsqueeze(1).float().div_(255.0), labels_all[sel]


def evaluate(model, idx, images, labels, batch_size, loss_fn):
    import torch
    if not idx:
        return None
    model.eval()
    total = 0.0
    with torch.no_grad():
        for x, y in batches(idx, batch_size * 2, images, labels):
            total += loss_fn(model(x), y).item() * x.shape[0]
    return total / len(idx)


def train(args):
    import torch
    import torch.nn as nn

    torch.set_num_threads(max(1, args.threads))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    try:
        os.nice(args.nice)
    except (AttributeError, OSError):
        pass
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    sess = read_session(args.session)
    images, labels, counts, steps, stride = load_samples(args.session, sess, args.max_samples)
    train_idx, val_idx = split(counts, args.val_fraction, args.seed)
    n, k = images.shape[0], len(sess["outputs"])
    if len(train_idx) == 0:
        raise TrainError("no training samples")
    log("%d samples from %d steps (every %d), %d train / %d val, %d shapes: %s"
        % (n, len(steps), stride, len(train_idx), len(val_idx), k, " ".join(sess["outputs"])))
    emit(event="start", samples=n, shapes=k, epochs=args.epochs)

    model = build_model(k)
    log("model: %d parameters" % sum(p.numel() for p in model.parameters()))
    loss_fn = nn.MSELoss() if args.loss == "mse" else nn.HuberLoss(delta=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(train_idx) / args.batch)
    total_steps = steps_per_epoch * args.epochs
    warmup = max(1, min(steps_per_epoch, total_steps // 20))

    def lr_at(step):
        if step < warmup:
            return (step + 1) / warmup
        p = (step - warmup) / max(1, total_steps - warmup)
        return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    gen = torch.Generator().manual_seed(args.seed)
    best, best_state, val_loss = None, None, None
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        order = list(train_idx)
        random.shuffle(order)
        total = 0.0
        for x, y in batches(order, args.batch, images, labels):
            if x.shape[0] < 2:
                continue   # BatchNorm needs more than one sample.
            x = augment(x, gen)
            loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * x.shape[0]
        train_loss = total / len(order)
        val_loss = evaluate(model, val_idx, images, labels, args.batch, loss_fn)
        if val_loss is None:
            val_loss = evaluate(model, train_idx, images, labels, args.batch, loss_fn)
        if best is None or val_loss < best:
            best = val_loss
            best_state = {kk: v.detach().clone() for kk, v in model.state_dict().items()}
        log("epoch %d/%d: loss %.5f, val_loss %.5f, %.1f s" % (epoch, args.epochs, train_loss, val_loss,
                                                                time.time() - t0))
        emit(event="epoch", epoch=epoch, epochs=args.epochs, loss=round(train_loss, 6), val_loss=round(val_loss, 6))

    model.load_state_dict(best_state)
    model.eval()

    os.makedirs(args.out, exist_ok=True)
    onnx_path = os.path.join(args.out, "personal.onnx")
    layers = export_onnx(model, sess["width"], sess["height"], k, onnx_path)

    # The reference: a few held-out images with the torch outputs, checked against the folded (exported) graph.
    ref_pool = val_idx if val_idx else train_idx
    count = min(8, len(ref_pool))
    ref_idx = [ref_pool[round(i * (len(ref_pool) - 1) / max(1, count - 1))] for i in range(count)]
    with torch.no_grad():
        x = images[torch.tensor(ref_idx)].unsqueeze(1).float() / 255.0
        ref = model(x)
        folded = folded_forward(layers, model.head, x)
    diff = (ref - folded).abs().max().item()
    if diff > 1e-3:
        raise TrainError("the exported graph does not match the model (max diff %g)" % diff)
    with open(os.path.join(args.out, "reference_inputs.bin"), "wb") as f:
        f.write(bytes(images[torch.tensor(ref_idx)].contiguous().flatten().tolist()))
    with open(os.path.join(args.out, "reference.json"), "w", encoding="utf-8") as f:
        json.dump({"inputs_index": ref_idx, "inputs_file": "reference_inputs.bin",
                   "width": sess["width"], "height": sess["height"],
                   "note": "inputs: uint8 images, input tensor = pixel / 255; outputs: raw model outputs (before clamp01)",
                   "outputs": [[float(v) for v in row] for row in ref.tolist()]}, f)

    spec = {"input": {"layout": "nchw", "size": [sess["width"], sess["height"]], "scale": 1.0 / 255.0,
                      "mean": [0.0], "std": [1.0]},
            "output_index": 0, "outputs": sess["outputs"], "activation": "clamp01",
            "trained": {"samples": n, "epochs": args.epochs, "val_loss": best, "created": int(time.time())}}
    tmp = os.path.join(args.out, "personal.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(spec, f, indent=2)
    os.replace(tmp, os.path.join(args.out, "personal.json"))
    try:
        import resource
        log("peak memory %.0f MB" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
    except ImportError:
        pass
    emit(event="done", model=os.path.abspath(onnx_path), val_loss=round(best, 6))


def main():
    p = argparse.ArgumentParser(description="Train a personal face model from a recorded session.")
    p.add_argument("--session", required=True, help="the session folder (session.json, step_*.bin)")
    p.add_argument("--out", help="the output folder (default <session>/model)")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--loss", choices=["mse", "huber"], default="mse")
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--max-samples", type=int, default=30000,
                   help="use every n-th sample above this many (memory: about 17 kB per sample)")
    p.add_argument("--nice", type=int, default=10, help="added to the process niceness")
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()
    if args.out is None:
        args.out = os.path.join(args.session, "model")
    try:
        if args.epochs < 1:
            raise TrainError("--epochs must be at least 1")
        try:
            import warnings
            warnings.filterwarnings("ignore", message=".*NumPy.*")   # torch without numpy warns; it is not used
            import torch  # noqa: F401
        except ImportError as e:
            raise TrainError("PyTorch is not available: %s" % e)
        train(args)
    except TrainError as e:
        emit(event="error", message=str(e))
        return 1
    except Exception as e:   # noqa: BLE001
        import traceback
        traceback.print_exc(file=sys.stderr)
        emit(event="error", message="%s: %s" % (type(e).__name__, e))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
