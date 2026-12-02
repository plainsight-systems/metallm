#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 3 ]]; then
    echo 'Usage: fetch-model.sh REPOSITORY COMMIT_REVISION DESTINATION' >&2
    exit 2
fi
if [[ ! "$2" =~ ^[[:xdigit:]]{40}$ ]]; then
    echo 'Supply a full immutable model commit revision, not a branch or tag.' >&2
    exit 2
fi
if ! command -v hf >/dev/null 2>&1; then
    echo 'Install the Hugging Face CLI (huggingface_hub) to download a model.' >&2
    exit 1
fi
exec hf download "$1" --revision "$2" --local-dir "$3"
