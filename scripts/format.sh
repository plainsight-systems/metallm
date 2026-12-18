#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source ./scripts/env.sh

case "${1:-}" in
    "") flags=(-i) ;;
    --check) flags=(--dry-run --Werror) ;;
    *) echo 'Usage: scripts/format.sh [--check]' >&2; exit 2 ;;
esac
files=()
while IFS= read -r -d '' file; do
    files+=("$file")
done < <(find include src tests apps benchmarks tools -type f \( -name '*.cpp' -o -name '*.hpp' -o -name '*.mm' -o -name '*.metal' \) -print0)
exec clang-format "${flags[@]}" "${files[@]}"
