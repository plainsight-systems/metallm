#!/usr/bin/env bash
set -euo pipefail
metallm_root="$(cd "$(dirname "$0")/../.." && pwd)"
# GUI launches need not inherit the developer's interactive shell PATH.
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
source "$metallm_root/scripts/env.sh"
if [[ ! -x "${metallm_llvm_prefix:-}/bin/clangd" ]]; then
    echo 'LLVM 22 is missing. Run scripts/bootstrap.sh from the repository.' >&2
    exit 1
fi
exec "$@"
