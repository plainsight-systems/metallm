#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
    echo 'metallm development requires an Apple silicon Mac.' >&2
    exit 1
fi
if ! command -v brew >/dev/null 2>&1; then
    echo 'Install Homebrew from https://brew.sh, then rerun this script.' >&2
    exit 1
fi
missing=()
for formula in cmake ninja llvm@22; do
    if ! brew list --versions "$formula" >/dev/null 2>&1; then
        missing+=("$formula")
    fi
done
if ! python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))' >/dev/null 2>&1; then
    missing+=(python)
fi
if [[ ${#missing[@]} -gt 0 ]]; then
    brew install "${missing[@]}"
fi
exec ./scripts/doctor.sh
