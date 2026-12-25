#!/usr/bin/env bash
# Build relocatable arm64 Release bundle of mlx-guided-server (+ mlx-swift_Cmlx.bundle Metal shaders).
# Requires Xcode with MetalToolchain (`xcodebuild -downloadComponent MetalToolchain` once per host).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DERIVED_DATA="${1:-${PKG_DIR}/.derived_data}"
DIST_DIR="${2:-${PKG_DIR}/dist}"

echo "[build_release] Building mlx-guided-server (Release, arm64) via xcodebuild..."
cd "${PKG_DIR}"
xcodebuild \
  -scheme mlx-guided-server \
  -destination "platform=macOS,arch=arm64" \
  -configuration Release \
  -derivedDataPath "${DERIVED_DATA}" \
  -skipMacroValidation \
  build

PRODUCTS_DIR="${DERIVED_DATA}/Build/Products/Release"
BIN_SRC="${PRODUCTS_DIR}/mlx-guided-server"
BUNDLE_SRC="${PRODUCTS_DIR}/mlx-swift_Cmlx.bundle"

if [[ ! -x "${BIN_SRC}" ]]; then
  echo "ERROR: Expected compiled binary at ${BIN_SRC}" >&2
  exit 1
fi
if [[ ! -d "${BUNDLE_SRC}" ]]; then
  echo "ERROR: Expected Metal shader bundle at ${BUNDLE_SRC}" >&2
  exit 1
fi

rm -rf "${DIST_DIR}"
mkdir -p "${DIST_DIR}"
cp -p "${BIN_SRC}" "${DIST_DIR}/mlx-guided-server"
cp -R "${BUNDLE_SRC}" "${DIST_DIR}/mlx-swift_Cmlx.bundle"

echo "[build_release] Staged relocatable bundle at ${DIST_DIR}:"
ls -lh "${DIST_DIR}/mlx-guided-server"
du -sh "${DIST_DIR}/mlx-swift_Cmlx.bundle"
