# Tuning suite

This fork adds a set of tuning and debugging tools to Babble Frame Runtime. They run on the Steam Frame together
with the normal tracking, and you use them from a browser on your PC (the tuning web UI) or in VR (the Babble tab
in the SteamVR dashboard).

| Feature | What it does | Where |
|---|---|---|
| [Camera preview and live values](#live-page) | See the cameras and every tracked value, raw and remapped | Web UI: Live |
| [Remapping](#remapping) | Per-signal sliders: ranges, deadzones, curves, smoothing, combining signals | Web UI: Remap |
| [Eye link and eye calibration](#eyes) | Make the two eyes consistent; guided per-eye calibration | Web UI: Remap → Eyes |
| [OSC routes and monitor](#osc) | Send face and eye to any host:port in any layout; see every OSC message | Web UI: OSC |
| [Custom face models](#custom-face-models) | Run your own `.onnx` or `.pte` face model | Web UI: Debug; Babble tab |
| [Personal face training](#personal-face-training) | Record prompted expressions and train a correction or a whole model for your face | Babble tab: Train Face; Web UI: Train |
| [Debugging](#debug-page) | Signal graphs, live settings, stats, log | Web UI: Debug |
| [`babble` command](#the-babble-command) | One command on the PC for the UI, restarts, logs and builds | WSL on the PC |

To build and install this fork on a headset, see [building.md](building.md).

## Opening the tuning web UI

The web UI is served by the runtime on the headset, on port 8099. On the PC, run (in WSL, or prefix with `wsl` in
PowerShell):

```sh
babble ui            # or: babble ui train / remap / osc / debug
```

It opens an SSH tunnel to the headset and opens `http://localhost:8099` in your browser; Ctrl+C closes it. The UI
works the same in the [simulator](#simulator) on the PC.

**In the headset**: Babble tab → Diagnostics → **Tuning Web UI** → **Open** opens the UI in Steam's browser in VR
(or the desktop browser in Desktop Mode). That row also shows how to reach the UI from other devices: `babble ui` with
the default setting, or the headset's address when the UI is open to the network.

Security: the UI can see your cameras and change every setting, so by default you reach it only through the SSH
tunnel. The setting is `web.bind` in `~/.config/babble-frame-runtime/config.json` on the headset:

```json
{"web": {"bind": "127.0.0.1"}}
```

`127.0.0.1` (the default) accepts only connections through the tunnel. `0.0.0.0` accepts any device on the
network; if you set that, also set `"token"` to a long random string and open
`http://<headset-ip>:8099/?token=<token>`. The connection is plain HTTP either way, so the tunnel is the safer
choice.

The web UI can be turned off without losing anything: Babble tab → Diagnostics → **Tuning Web UI**, or the live
setting `/web/enabled`. Remapping, the eye link, the correction and the OSC routes keep running from the saved
files while it is off.

## Live page

- **Cameras**: MJPEG previews of the eye cameras and the face camera. They only use CPU while a browser shows
  them (pick the frame rate or pause them at the top). Close the page when you are done: the previews share the
  Wi-Fi with VR streaming.
- **Eye gaze**: both eyes' gaze, raw (hollow) and mapped (filled).
- **Signals**: every signal with a raw bar and a mapped bar. Values that the mapping changes are highlighted.
  Signals whose name starts with `_` are internal (debug values of the pipelines) and are hidden unless you tick
  *internal*.

## Remapping

Every value goes through the remap stage between the tracking models and the outputs:

```
face/eye models → raw values → [correction] → per-signal mapping → [eye link] → mapped values → outputs (VRCFT, OSC, …)
```

Select a signal on the Remap page to edit its map. A signal without a map passes through unchanged. The editor
shows the transfer curve (input → output) with a live dot, a bar for each step of the mapping, and the last 10
seconds of raw and mapped values.

The steps of a map, in order:

1. **Source**: the input signal (default: the signal itself), then the **combine steps**. Each step combines the
   value so far with *scale × another signal* using max, min, average (with a weight), add, subtract or
   multiply. Steps run top to bottom, for example `max(jawOpen, 0.5×mouthFunnel)` followed by
   `add(·, tongueOut)`. A step whose signal does not exist yet is skipped.
2. **Input**: input min/max (the raw values that map to 0 and 1), optional **input center** (a two-sided range:
   each side of the center scales on its own, so gaze centres where the eye looks straight ahead), clamp, auto
   calibrate (widen the range to what was seen), minimum confidence (hold the last value while tracking is
   unsure).
3. **Deadzone / ceiling / center deadzone** on the normalized 0..1 value.
4. **Invert** and **curve**: linear, gamma, smoothstep, ease in/out, S-curve, exponential, or custom points.
5. **Gain / offset**, then **output** min/max, **mix** (blend with the source), clamp.
6. **Smoothing**: EMA (separate rise and fall speeds) or One Euro, then hysteresis.
7. **Rate limit** (max speed, separately for falling), then **snap** to the ends.

Tools on the page:

- **Copy to / link L/R**: copy a map to the mirrored signal (Left ↔ Right swapped in all source names), or apply
  every change to both.
- **Hide output**: drop a signal from every output.
- **Bypass**: pass everything through unchanged, to compare.
- **Calibration** (top row): record a signal (or all) while you move through its full range, then *Apply*. It sets
  the input range from the 5th to the 95th percentile, so a blink or a glitch does not stretch it.
- **Profiles**: save, load, duplicate, import and export as JSON. The active profile autosaves; profiles are in
  `~/.config/babble-frame-runtime/remap_profiles/` on the headset.

The remapping is compiled into a plan when the profile changes, so it costs almost nothing per update, and the
step-by-step debug data is only computed while the web UI shows it.

## Eyes

The **Eyes** panel on the Remap page has two parts.

**Eye link** runs after the per-signal mapping and keeps the two eyes consistent (in the manner of EyeTrackVR's
eye coupling and VRCFaceTracking's eyelid blend). *Use recommended link* sets all of it; *Independent* turns it off.

- **Lids**: *Sync* averages small differences between the eyes away and lets a wink through (differences above
  *sync up to × wink at* pass unchanged; after a wink it blends back in over *re-sync time*). *Average* always
  averages. **Blink coupling** turns a short one-sided close into a blink of both eyes, so a blink that one eye
  sees late does not show as a wink. **Link widen / squint** apply the same sync to those.
- **Gaze**: *Linked with vergence* gives both eyes one direction plus a limited inward turn for near objects (never
  outward); *Linked* gives both the same direction; *Follow left/right eye* copies one eye. **Shared vertical**
  gives both eyes one up/down value, weighted by how open each eye is. **Closed eye follows** makes a closed eye
  copy the open eye's gaze, so it does not wander during a wink.

**Guided eye calibration** measures each eye on its own: neutral, closed, wide, squint and the four gaze
directions (about 30 s; the browser on the PC speaks the steps, so turn the PC sound up). It then proposes per-eye input ranges: closed → 0 and neutral → 1 for the lid,
neutral → 0 and full → 1 for widen and squint, and a centred range for gaze, so both eyes look straight ahead at 0.
Steps that did not give a usable range are skipped with the reason; nothing changes until you click *Apply*.

## OSC

**Routes** send one group of signals (face, eye or all) to one host:port with one layout. Use separate routes for
face and eye on different ports. All routes start off. Per route:

| Setting | |
|---|---|
| Layout | `vrcft_v2` (VRChat avatar parameters, VRCFaceTracking v2 names), `vrcft_v2_binary` (binary-encoded bool parameters), `baballonia` (what the VRCFT Babble module reads), `etvr` (EyeTrackVR / legacy eye parameters), `resonite` (`/babble/face/…`, `/babble/eye/…`), `passthrough` (every signal as `<prefix>/<name>`), or `custom` |
| Custom mappings | address + expression, added to the layout (or the whole list for `custom`). Expressions: a signal, a number, `avg/max/min/sum(a, b, …)`, `sub`, `mul`, `inv`, `neg`, `abs`, `clamp`, `pos`, `negpart`, nested |
| Prefix | replaces `{prefix}` in addresses |
| Bundle, max rate, only changed, keepalive | how and when values are sent |

Routes are saved in `~/.config/babble-frame-runtime/settings.json` (`/sinks/router/routes`).

The **Monitor** lists every address that any OSC output sends: sender, destination, source expression, last value,
count and rate. **Listen** on a UDP port (for example 9001, where VRChat sends the avatar's parameters back) shows
what comes back; rows that were sent and also received turn green. The **message log** shows recent messages, and
**Test send** sends one value to any address.

## Custom face models

The face pipeline can run your own model instead of the built-in one.

1. Copy the model to the headset:

   ```sh
   scp my_face.onnx frame:~/.config/babble-frame-runtime/models/
   ```

2. Web UI → Debug → **Face model**: choose *Custom*, pick the file, *Use*. (Babble tab → Mouth → **Face Model**
   switches between Built-in and Custom.) The model is swapped on the next camera frame; if it fails to load, the
   current model keeps running and the card shows the error.

`.onnx` models run with ONNX Runtime, `.pte` models with ExecuTorch. A model with the Baballonia contract
(input `[1, 1, 224, 224]` grayscale in 0..1, output 45 blendshapes in the Baballonia order) needs nothing else. Any
other model needs a description next to it with the same name and `.json`:

```json
{
  "input": {"layout": "nchw", "scale": 0.00392157, "mean": [0], "std": [1], "size": [224, 224]},
  "output_index": 0,
  "outputs": ["jawOpen", "mouthFunnel", "myNewShape", ""],
  "activation": "none",
  "output_scale": 1,
  "output_offset": 0
}
```

- `input`: the image is grayscale; each input value is `(pixel × scale − mean[c]) / std[c]` for channel `c` (1–4
  channels, the same pixel in each). `size` is only used for dynamic image dimensions.
- `outputs`: the signal name of each output value. New names become new signals that remap and the OSC router can
  use; `""` drops a value. Without a list, a model with 45 outputs uses the Baballonia names.
- `activation`: `none`, `sigmoid` or `clamp01`, then `× output_scale + output_offset`.

The full format is in [`runtime/src/model/model_spec.h`](../runtime/src/model/model_spec.h).

## Personal face training

Train the tracking for your own face by recording prompted expressions.

**Recording.** Babble tab → **Train Face** (in VR), or the web UI's Train tab. *Record All* goes through 33 steps in
groups (Neutral, Jaw, Mouth, Lips, Cheeks, Nose, Tongue), about 4–5 minutes. Each step shows the instruction, a
countdown and a strength bar to follow, and the headset beeps at each phase:

| Sound | Phase |
|---|---|
| two low beeps | get ready (read the instruction) |
| high beep | now: move into the expression, following the bar |
| (silence) | hold it |
| middle beep | relax |
| chime | all steps done |

**Redoing steps.** Every step is stored on its own. *Redo* records one step again, *Redo group* a whole group (for
example only the tongue), × deletes a take, *Record missing* and *Redo poor steps* do what they say. A new take
replaces the old one only when it completes; *Stop* keeps the earlier take. Training always uses the latest take of
each step.

Each take gets a score: how well the current model already followed it. A low score means either the take went
wrong (redo it) or the model does not see that expression well (which is what training fixes).

**Training.** Two ways, from the same recording:

1. **Correction** (seconds). Learns how the current model's outputs differ from the prompted expressions and
   corrects them, keeping the current model. Only the expressions you recorded are corrected. *Train and use* turns
   it on; it is stored in the remap profile.
2. **Personal model** (minutes). Trains a whole face model on your recording with PyTorch on the headset, in the
   background at low priority; best while you are not in VR. *Use model* installs it as a custom model
   (`personal-<session>.onnx`) and switches to it (the correction is turned off, because it was trained for the
   other model). *Back to built-in* switches back.

After redoing steps, train again. *New session* starts an empty recording; old sessions stay in
`~/.local/share/babble-frame-runtime/training/` on the headset.

The personal model needs a Python with PyTorch on the headset, by default `~/edge-inference/.venv/bin/python`
(the one used to build ExecuTorch, see [building.md](building.md)); set `training.python` in `config.json` to use
another. The trainer can also be run by hand: [`tools/train/README.md`](../tools/train/README.md).

## Debug page

- **Signal graph**: pick any signals; raw (dashed) and mapped (solid) over 5–30 s.
- **Face model**: see [Custom face models](#custom-face-models).
- **Live settings**: the same settings as the Babble tab.
- **Stats** and **runtime** info, and the **log**.

## The `babble` command

A helper for the PC (WSL), installed as a link to [`tools/babble`](../tools/babble):

```sh
sudo ln -sf "$PWD/tools/babble" /usr/local/bin/babble     # once, from the repository root, in WSL
```

| Command | |
|---|---|
| `babble ui [page]` | open the tuning web UI through an SSH tunnel |
| `babble status` | is the headset reachable, which runtime runs, is the UI up |
| `babble restart` | restart the Babble runtime (SteamVR keeps running) |
| `babble logs` | follow the runtime log |
| `babble ssh` | a shell on the headset |
| `babble build` | copy the source to the headset and build it; then `babble restart` |
| `babble unlock` | unlock the SSH key (once per PC boot; the other commands do it when needed) |

It uses the `frame` host from `~/.ssh/config` and the key `~/.ssh/frame_ed25519` (see
[building.md](building.md)); `BABBLE_FRAME`, `BABBLE_KEY` and `BABBLE_PORT` change them. From PowerShell, prefix
it with `wsl`: `wsl babble ui train`.

## Simulator

The remapping, OSC router, web UI and training run on any Linux PC (or WSL) with fake tracking data, without a
headset:

```sh
bash host/build.sh                                         # builds and runs the host tests
./build-host/babble_sim --static-dir runtime/web           # then open http://localhost:8099
```

The fake face follows the training prompts at half strength, so the whole training flow (record, redo, correction)
can be tried. `BABBLE_SIM_PYTHON=<python with torch>` enables the model trainer in the simulator.

## Where things are stored (on the headset)

| Path | |
|---|---|
| `~/.config/babble-frame-runtime/config.json` | your own config (for example `web.bind`, `training.python`) |
| `~/.config/babble-frame-runtime/settings.json` | settings saved by the UIs, including the OSC routes |
| `~/.config/babble-frame-runtime/remap_profiles/` | remap profiles (with the eye link and the correction) |
| `~/.config/babble-frame-runtime/models/` | custom face models and their descriptions |
| `~/.local/share/babble-frame-runtime/training/` | training sessions (recordings, corrections, trained models) |
| `~/.local/state/babble-frame-runtime/runtime.log` | the log |
