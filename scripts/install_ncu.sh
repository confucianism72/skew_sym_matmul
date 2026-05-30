#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INSTALLER="/mnt/hdfs/wenhe/nsight-compute-linux-2024.3.1.2-34702747.run"
PREFIX="${ROOT}/tools/ncu"

if [[ -x "${PREFIX}/bin/ncu" ]]; then
  echo "Nsight Compute already installed at ${PREFIX}/bin/ncu"
  exit 0
fi

if [[ ! -f "${INSTALLER}" ]]; then
  echo "Installer not found: ${INSTALLER}" >&2
  exit 1
fi

mkdir -p "${PREFIX}"
chmod +x "${INSTALLER}"
"${INSTALLER}" --quiet --accept --targetpath="${PREFIX}"

if [[ ! -x "${PREFIX}/bin/ncu" ]]; then
  echo "Installation finished but ncu binary was not found under ${PREFIX}/bin" >&2
  exit 1
fi

echo "Installed Nsight Compute to ${PREFIX}/bin/ncu"
