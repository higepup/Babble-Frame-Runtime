<p align="center"><img src="runtime/resources/icons/bfr_logo_128.png" alt="Babble Frame Runtime" width="128"></p>

# Babble Frame Runtime

Eye and mouth expression tracking that runs on the Steam Frame itself, sent to VRChat, Resonite, VRCFaceTracking
or any OSC app. This fork of [Project-Babble/Babble-Frame-Runtime](https://github.com/Project-Babble/Babble-Frame-Runtime)
adds a tuning suite: a web UI and in-VR tools for remapping, eye linking, OSC routing, custom face models and
personal face training.

Documentation is on the **[wiki](https://github.com/higepup/Babble-Frame-Runtime/wiki)**.

## Install

On the Steam Frame, switch to Desktop Mode, open Konsole and paste:

```
curl -fsSL https://raw.githubusercontent.com/higepup/Babble-Frame-Runtime/feature/tuning-suite/tools/get.sh | BABBLE_REPO=https://github.com/higepup/Babble-Frame-Runtime bash
```

It installs the newest release in your home folder, replacing any other Babble install, and restarts SteamVR.
Then choose where the tracking goes:

- **VRChat:** turn on **VRChat Native** (Babble tab → Outputs). It sends straight into VRChat's own face tracking,
  with nothing to install on the PC.
- **Resonite:** turn on **Babble OSC** (Babble tab → Outputs, port 8888) and add `-ForceBabble` to Resonite's
  launch options. Resonite's built-in Babble driver reads the eyes and face, with nothing to install on the PC.
- **Other OSC apps:** the web UI's OSC page sends any signal to any host and port, in several layouts.
- **VRCFaceTracking** (on by default): only needed for VRChat avatars with custom VRCFT face tracking parameters.
  Install the
  [Baballonia module](https://raw.githubusercontent.com/Project-Babble/Babble-Frame-Runtime/refs/heads/main/VRCFaceTracking.Baballonia_v4.0.0.zip)
  in VRCFaceTracking on the PC.

Updates, uninstalling and installer options: [Installing](https://github.com/higepup/Babble-Frame-Runtime/wiki/Installing).

## Build

The runtime builds on the headset; the PC copies the source over SSH. Once SSH to the headset (host `frame`) and
the dependencies are set up, from WSL in this repository:

```sh
tools/sync_to_frame.sh --host frame                          # first time: build ExecuTorch on the headset
ssh frame 'cd ~/babble-frame-runtime/src && tools/build_executorch.sh'
tools/sync_to_frame.sh --host frame --build --tests          # build and test the runtime (or: babble build)
ssh frame ~/babble-frame-runtime/build/babble/bin/linuxarm64/babble-setup   # first time: register with SteamVR
babble restart                                               # after later builds
```

The full steps (SSH setup, the ExecuTorch submodule and other dependencies, the simulator on the PC):
[Building](https://github.com/higepup/Babble-Frame-Runtime/wiki/Building).

## Usage

- **SteamVR Settings → Expression Tracking:** turn mouth and eye tracking on and off.
- **Babble tab** in the SteamVR dashboard: status, settings, cameras, outputs and face training.
- **Tuning web UI:** in VR, Babble tab → Diagnostics → Tuning Web UI → **Open**; from the PC, run `babble ui`
  (`wsl babble ui` in PowerShell), which opens `http://localhost:8099` through an SSH tunnel.

What each page does: [Tuning Suite](https://github.com/higepup/Babble-Frame-Runtime/wiki/Tuning-Suite).

## License

[GNU General Public License v3.0](LICENSE). Third-party code in `third_party/` keeps its own license.
