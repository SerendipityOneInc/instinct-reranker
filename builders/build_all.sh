#!/usr/bin/env bash
# Compatibility entry point; see build_eval_set.sh and README.md.
set -euo pipefail
B=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec bash "$B/build_eval_set.sh" "$@"
