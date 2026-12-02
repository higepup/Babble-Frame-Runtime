# Building and installing this fork

The runtime is built on the Steam Frame itself (arm64 SteamOS); there is no cross-compile. The PC copies the source
over SSH and starts the build. The parts that do not need the headset (remapping, OSC router, web UI, training) also
build on the PC for tests and the [simulator](tuning-suite.md#simulator).

The commands below assume a Windows PC with WSL (Ubuntu); on a Linux PC, run the WSL commands directly.

## 1. The headset: Developer Mode and SSH

1. In the Steam UI, **Settings → System → Enable Developer Mode**. A **Developer** section appears; use **Set User
   Password** there. This one password is also used for `sudo` and remote desktop, so make it long and unique.
2. Switch to Desktop Mode, open Konsole and note the address and SSH fingerprint:

   ```sh
   ip -4 -brief addr | grep -v '^lo'
   systemctl is-active sshd || sudo systemctl enable --now sshd
   ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub
   ```

   Give the headset a fixed address in your router (DHCP reservation) so it does not change.

## 2. The PC: an SSH key for the headset

In WSL:

```sh
ssh-keygen -t ed25519 -f ~/.ssh/frame_ed25519 -C frame-dev      # a passphrase is recommended
cat >> ~/.ssh/config <<'EOF'

Host frame
    HostName <headset IP>
    User steamos
    IdentityFile ~/.ssh/frame_ed25519
    IdentitiesOnly yes
EOF
chmod 600 ~/.ssh/config
ssh-copy-id -i ~/.ssh/frame_ed25519.pub frame     # compare the fingerprint with step 1 before typing "yes"
```

Then lock the headset's SSH down to keys only (in `ssh frame`; keep that session open until a second one works):

```sh
sudo tee /etc/ssh/sshd_config.d/10-frame-dev.conf >/dev/null <<'EOF'
PasswordAuthentication no
KbdInteractiveAuthentication no
AuthenticationMethods publickey
PermitRootLogin no
AllowUsers steamos
MaxAuthTries 3
X11Forwarding no
EOF
sudo sshd -t && sudo systemctl reload sshd
sudo sshd -T | grep -Ei '^(passwordauthentication|permitrootlogin|allowusers) '
```

Optionally, limit the key to your PC's address: prefix its line in the headset's `~/.ssh/authorized_keys` with
`from="<PC IP>" `. SteamOS updates may reset files outside your home folder; check `sshd -T` again after one.
Never forward port 22 (or 8099) in your router, and turn SSH off (`sudo systemctl disable --now sshd`) when you are
not developing.

**Unlocking the key.** The build scripts and the [`babble` command](tuning-suite.md#the-babble-command) use an
agent at a fixed socket, so a key with a passphrase is unlocked once per PC boot:

```sh
ssh-agent -a ~/.ssh/agent.sock                                   # once per boot (babble unlock does both)
SSH_AUTH_SOCK=~/.ssh/agent.sock ssh-add ~/.ssh/frame_ed25519
```

## 3. Dependencies

**ExecuTorch** is a git submodule. Fetch it and the parts it needs on the PC; turn off line-ending conversion, or
the shell scripts break on Linux:

```sh
git -c core.autocrlf=false submodule update --init --depth 1 third_party/executorch
git -c core.autocrlf=false -C third_party/executorch submodule update --init --depth 1 \
    backends/xnnpack/third-party/{FP16,FXdiv,XNNPACK,cpuinfo,pthreadpool} \
    third-party/flatbuffers third-party/flatcc third-party/json third-party/gflags
```

**Python with PyTorch on the headset** (for building ExecuTorch and for training personal face models), in your
home folder, without `sudo`:

```sh
ssh frame
python3 -m venv ~/edge-inference/.venv
~/edge-inference/.venv/bin/pip install torch pyyaml zstd
```

**Build tools on the headset.** Check with `for t in gcc g++ make cmake ninja git rsync; do command -v $t; done`.
If any are missing: `sudo steamos-readonly disable`, `sudo pacman -S --needed base-devel cmake ninja rsync git`,
`sudo steamos-readonly enable`. Do not run `pacman -Syu`; SteamOS updates come through Steam.

**ONNX Runtime** (optional, for custom `.onnx` face models). Its GitHub repository no longer exists; the official
build is Microsoft's NuGet package `Microsoft.ML.OnnxRuntime`, which has the headers and the arm64 Linux library.
This fork was tested with 1.32.0:

```sh
cd /tmp && curl -fLO https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/1.32.0/microsoft.ml.onnxruntime.1.32.0.nupkg
# Check: the SHA-512 must match the x-ms-meta-SHA512 header (base64) that the same URL returns with curl -I.
mkdir -p ort && cd ort && unzip -q ../microsoft.ml.onnxruntime.1.32.0.nupkg \
    'build/native/include/*' 'runtimes/linux-arm64/native/libonnxruntime.so' LICENSE ThirdPartyNotices.txt
mkdir -p onnxruntime/include onnxruntime/lib
mv build/native/include/* onnxruntime/include/ && mv runtimes/linux-arm64/native/libonnxruntime.so onnxruntime/lib/
mv LICENSE ThirdPartyNotices.txt onnxruntime/
rsync -a onnxruntime/ frame:babble-frame-runtime/onnxruntime/
```

The build only needs the headers; the runtime loads the library at run time and the build copies it next to
`babble-runtime`. Without it everything works except `.onnx` models. For the PC build, put the same folder next to
the repository as `../onnxruntime-1.32.0` (headers only are enough).

## 4. Build on the headset

ExecuTorch, once (it installs to `~/babble-frame-runtime/et-install`, where the runtime build looks for it):

```sh
tools/sync_to_frame.sh --host frame                   # in WSL, from the repository
ssh frame 'cd ~/babble-frame-runtime/src && nohup tools/build_executorch.sh > ~/et-build.log 2>&1 &'
```

The runtime, every time (copy, build, run the unit tests):

```sh
tools/sync_to_frame.sh --host frame --build --tests   # or: babble build
```

The source goes to `~/babble-frame-runtime/src` and the driver to `~/babble-frame-runtime/build/babble`. The
script never restarts anything.

## 5. Install and run

The first time, register the dev build with SteamVR. This also unregisters any other Babble install (such as a
release from `get.sh`), and restarts SteamVR:

```sh
ssh frame ~/babble-frame-runtime/build/babble/bin/linuxarm64/babble-setup
```

If a Babble runtime is already running, `babble-setup` does not restart SteamVR; then restart it yourself:
`ssh frame systemctl --user restart steamvr.service`.

After later builds, restart only the runtime (the driver starts the new one; SteamVR keeps running):

```sh
babble restart                     # or: ssh frame pkill -TERM -x babble-runtime
```

The tuning UI listens only on the headset itself by default. Open it from the PC through the SSH tunnel with
`babble ui`, or in VR from Babble tab → Diagnostics → **Tuning Web UI** → **Open** (see
[tuning-suite.md](tuning-suite.md#opening-the-tuning-web-ui) for opening it to the network instead).

**Back to a release build**: on the headset, run an install command from the [README](../README.md#installing-this-fork)
(this fork's releases) or the [upstream one](../README.md#install).

## 6. On the PC: tests and the simulator

```sh
sudo apt install g++ cmake ninja-build          # once, in WSL
bash host/build.sh                              # build-host/: the host tests and the simulator
./build-host/babble_sim --static-dir runtime/web
```

`host/build.sh` uses Docker (`host/Dockerfile`) instead when the tools are not installed.

## 7. Releases (GitHub Actions)

Pushing a version tag builds a release on GitHub's arm64 runners and publishes it as a GitHub release with its
`.sha256`, which `get.sh` and the runtime updater check:

```sh
git tag V1.4-Beta-1 && git push origin V1.4-Beta-1
```

- The tag is `Vx.x-Stage[-N]`, with Stage Alpha, Beta, RC or Release; anything else fails the build. Alpha, Beta
  and RC tags become pre-releases.
- Releases use the `release` profile and run the unit tests first ([`.github/workflows/build.yml`](../.github/workflows/build.yml)).
- A release built in this repository updates only from this repository's releases (the build sets `update.repo` to
  it, through `-DBABBLE_UPDATE_REPO`), so an installed fork build is never replaced by an upstream one. A new
  release needs a higher version than the installed one.
- **Actions → Build → Run workflow** builds without a tag: a test build, or a release with a custom name, notes or
  a Steam upload.
- [`ci.yml`](../.github/workflows/ci.yml) builds the dev and release profiles on every push to `main` or a
  `feature/` branch, and on pull requests.

ExecuTorch is cached per submodule commit, so only the first run (or one after an ExecuTorch bump) takes long.
