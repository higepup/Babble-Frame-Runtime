# Personal face model trainer

`train_face.py` trains a small CNN on a training session recorded by the runtime (the format is described in
`runtime/src/train/trainer.h`) and writes an ONNX model for the face pipeline's custom-model mode. It needs only
PyTorch (numpy is not used); the ONNX file is written by `onnx_writer.py`, a dependency-free protobuf writer.

## Run by hand

```sh
PY=~/edge-inference/.venv/bin/python          # any Python with torch
$PY train_face.py --session <data dir>/training/<session> --out <data dir>/training/<session>/model \
    [--epochs 25] [--threads 4]
```

Other options: `--batch 64`, `--lr 2e-3`, `--loss mse|huber`, `--val-fraction 0.1`, `--max-samples 30000` (every
n-th sample is used above this, about 17 kB of memory per sample), `--nice 10`, `--seed 1`.

Output in `--out`:

| file | |
|---|---|
| `personal.onnx` | input `[1, 1, H, W]` float32 = pixel / 255, output `[1, K]` (raw; the runtime clamps to 0..1) |
| `personal.json` | the model description (`runtime/src/model/model_spec.h`): input size / scale, the K output names, `clamp01` |
| `reference.json`, `reference_inputs.bin` | up to 8 held-out images (uint8, H x W each) and the torch outputs for them, to check the ONNX file with an ONNX runtime |

K is the number of shapes that the session's routine covers (any nonzero target), in the order of `session.json`
`"shapes"`. Progress goes to stdout as JSON lines (`start`, `epoch`, `done`, `error`), details to stderr; the exit
code is 0 on success.

The model: six 3x3 conv blocks (16, 32, 48, 64, 96 channels with stride 2, then 96 with stride 1; BatchNorm + ReLU,
BatchNorm folded into the convs on export), global average pooling and a linear layer, about 185k parameters.
Training uses augmentation (shift +-6 px, scale +-6 %, small rotation, brightness / contrast, blur, noise), holds
out contiguous chunks of every step for validation, AdamW with a cosine schedule, and exports the epoch with the
lowest validation loss.

## Test with a synthetic session

```sh
$PY make_synthetic_session.py /tmp/syn --fps 30 --repeat 3
$PY train_face.py --session /tmp/syn --epochs 3
```

The synthetic images encode `jawOpen`, `mouthSmileLeft` and `tongueOut` as blobs, so the validation loss should drop
well below 0.01 within a few epochs. On the headset (8-core ARM, 4 threads) an epoch takes about 2.4 ms per sample.
