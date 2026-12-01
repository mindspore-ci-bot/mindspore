#!/usr/bin/env bash
set -euo pipefail
exec "${OPDEV_BUILD_PYTHON:-python}" -m opdev.portable_build "$@"
