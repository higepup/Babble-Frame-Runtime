<p align="center"><img src="runtime/resources/icons/bfr_logo_128.png" alt="Babble Frame Runtime" width="128"></p>

# Babble Frame Runtime

Eye and mouth expression tracking that runs on the Steam Frame itself.

Babble Frame Runtime reads the Steam Frame's eye cameras, and a wired Babble face tracker for the mouth, and runs a set of optimized neural networks to output expression values (eye openness, widening, pupil dilation; jaw, lips, cheeks and
tongue), which it sends to VRCFaceTracking on your PC.

It is installed as a SteamVR driver for settings integration. The driver starts the runtime as a separate process and restarts it if it stops,
so a problem in the runtime never affects SteamVR.

## Features

- **Eye expressions:** openness, widen and pupil dilation per eye.
- **Mouth tracking:** 43 blendshapes from a wired Babble face tracker plugged into the headset.
- **Gaze:** each eye's own gaze from the headset's eye service, or SteamVR's combined gaze.
- **Presence:** tracking pauses while the headset is off the head (proximity sensor), and the cameras turn off.
- **SteamVR Settings:** an Expression Tracking section to turn mouth and eye tracking on and off and set the eye
  tracking rate.
- **Outputs:**
  - OSC in the Baballonia format for VRCFaceTracking.
  - A plugin interface for other outputs.
- **Dataset capture:** an optional guided recording app, installed from the overlay's Diagnostics page. 

Work in progress. The mouth and eye models are prototypes; the runtime keeps models swappable so better ones can be
dropped in.

## Tuning suite (this fork)

This fork adds tools for tuning and debugging the tracking, used from a browser on your PC (a tuning web UI that
the runtime serves) or in VR (the Babble tab):

- **Live view:** the eye and face camera previews, and every tracked value before and after remapping.
- **Remapping:** per-signal sliders (ranges, deadzones, curves, gain, smoothing, rate limits), combining signals,
  calibration, and profiles.
- **Eyes:** linking the two eyes (lid sync with winks, blink coupling, gaze vergence) and a guided per-eye
  calibration.
- **OSC:** routes that send face and eye to any host:port in the VRCFT v2, Baballonia, EyeTrackVR, Resonite or a
  custom layout, and a monitor that shows every OSC message sent and received.
- **Custom face models:** run your own `.onnx` or `.pte` model.
- **Personal face training:** prompted expressions, recorded and redone step by step, then a fast correction or a
  whole face model trained on the headset.

Guide: [docs/tuning-suite.md](docs/tuning-suite.md).

### Installing this fork

- **A release build:** on the headset, in Desktop Mode, in Konsole (this replaces any other Babble install):

  ```
  curl -fsSL https://raw.githubusercontent.com/higepup/Babble-Frame-Runtime/feature/tuning-suite/tools/get.sh | BABBLE_REPO=https://github.com/higepup/Babble-Frame-Runtime bash
  ```

  Fork builds update only from this fork's releases. The installer and the updater read releases without signing
  in, so they work only while the repository is public; for a private repository, download the `.tar.xz` from its
  Releases page, unpack it on the headset and run `./install.sh`.
- **From source:** set up SSH to the headset, build on it with `babble build`, register it once with
  `babble-setup`, then use `babble restart` after each build. The steps are in
  [docs/building.md](docs/building.md).

### Opening the tuning web UI

- **In VR:** Babble tab → Diagnostics → **Tuning Web UI** → **Open**. It opens in Steam's browser on the headset.
- **From a PC:** run `babble ui` (in WSL, or `wsl babble ui` in PowerShell). It opens an SSH tunnel and
  `http://localhost:8099` in your browser.

By default the UI accepts only connections from the headset itself (and so through the tunnel). To open it to
your network, see [the guide](docs/tuning-suite.md#opening-the-tuning-web-ui).

## Install

On the Steam Frame, switch to Desktop Mode, open Konsole and paste:

```
curl -fsSL https://raw.githubusercontent.com/Project-Babble/Babble-Frame-Runtime/main/tools/get.sh | bash
```

It downloads the newest release, checks it against the release's SHA-256 checksum, installs it in your home folder and restarts SteamVR. Its settings are in SteamVR Settings, under Expression Tracking. The Babble tab in the SteamVR dashboard is on after you install, and updates appear there next to the version. To hide the tab, turn off Show App Window.
To uninstall, run `~/.local/share/babble-frame-runtime/uninstall.sh`.

## VRCFT Module

Until further notice, this [VRCFT Module](https://raw.githubusercontent.com/Project-Babble/Babble-Frame-Runtime/refs/heads/main/VRCFaceTracking.Baballonia_v4.0.0.zip) is required 

## Building from source

1. Get the source on a PC and copy it to the headset.
2. Build ExecuTorch once, then build the driver, on the headset.
3. Register the driver with `vrpathreg.sh`, then restart SteamVR.

The step-by-step version, with SSH setup, dependencies and the `babble` helper command, is in
[docs/building.md](docs/building.md).


## Build profiles

`-DBABBLE_PROFILE=release` (what releases ship) builds the USB Babble tracker as the only mouth; it leaves out the
Frame's front-port mouth cameras and their camera arbiter, the visualizer launcher, the camera-stream switch and the
unused models. Every profile has all three outputs: VRCFaceTracking, VRChat Native and Babble OSC. The default, `dev`, builds everything including unfinished features. 
## License

Licensed under the [GNU General Public License v3.0](LICENSE). Third-party code in `third_party/` keeps its own license.
