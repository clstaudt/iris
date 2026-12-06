# Building the Ubuntu package

```bash
cd ui
npm run dist:linux      # -> ui/release/Iris-<version>-linux-amd64.deb
```

Build on Ubuntu 24.04 (x64), with [uv](https://docs.astral.sh/uv/getting-started/installation/), Node.js and PortAudio (`sudo apt install libportaudio2`, which the core's check needs). The package then runs on Ubuntu 24.04 and later: the frozen core needs the C library of the system it was built on, or a newer one.

`ui/scripts/package-linux.sh` does what the macOS build does ([Building the macOS app](building-the-macos-app.md)): it freezes the Python core with PyInstaller and checks that every engine imports in it, builds the UI, writes the third-party notices, and runs electron-builder, which writes the `.deb`. The core has no MLX on Linux: speech recognition runs on faster-whisper, and torch comes from PyTorch's CPU-only index.

To install it:

```bash
sudo apt install ./Iris-<version>-linux-amd64.deb
```

It installs Iris in `/opt/Iris` and adds it to the applications, and apt installs PortAudio (`libportaudio2`) with it, which the core opens the microphone and speaker through. On Ubuntu 24.04 and later it also installs an AppArmor profile, which lets Electron's sandbox start.

To smoke test the core in the package, as the app starts it:

```bash
python packaging/smoke_core.py ui/release/linux-unpacked/resources/iris-rpc/iris-rpc
```
