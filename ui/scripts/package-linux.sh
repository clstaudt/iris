#!/usr/bin/env bash
# Build Iris for Ubuntu (x64) as a .deb package: the frozen Python core, the
# UI, and the app around them; see docs/building-the-linux-app.md.
#
#   cd ui && npm run dist:linux    ->  ui/release/Iris-<version>-linux-amd64.deb
#
# Run it on the oldest Ubuntu the package is for (24.04): the frozen core
# needs the C library of the system it was built on, or a newer one.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"

echo "== Python core (PyInstaller)"
cd "$ROOT/packaging"
# The core is frozen from a build environment of its own, on uv's standalone
# Python and the locked dependencies, as for the macOS app
export UV_PROJECT_ENVIRONMENT="$ROOT/packaging/.venv"
uv sync --project "$ROOT" --managed-python --python 3.13 --locked --no-dev --quiet
uv pip install --quiet --python .venv "pyinstaller>=6.11"
.venv/bin/pyinstaller --noconfirm --clean --log-level WARN iris-rpc.spec

# Every engine must import inside the bundle
./dist/iris-rpc/iris-rpc --check

echo "== UI"
cd "$ROOT/ui"
npm run build

echo "== Third-party notices"
"$ROOT/packaging/.venv/bin/python" -I "$ROOT/packaging/notices.py"

echo "== Package"
npx electron-builder --linux deb --x64 --publish never
ls -lh release/*.deb
