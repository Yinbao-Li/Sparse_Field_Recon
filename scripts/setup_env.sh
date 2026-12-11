#!/usr/bin/env bash
# Source from the repository root:  source scripts/setup_env.sh
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export SFR_ROOT="$ROOT"
export SFR_DATA_ROOT="${SFR_DATA_ROOT:-$ROOT/data}"
export RECFNO_DATA_ROOT="$SFR_DATA_ROOT"
export PYTHONPATH="$ROOT:$ROOT/scripts:$ROOT/third_party/recfno:$ROOT/third_party/pylib${PYTHONPATH:+:$PYTHONPATH}"
echo "SFR_ROOT=$SFR_ROOT"
echo "SFR_DATA_ROOT=$SFR_DATA_ROOT"
