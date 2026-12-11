#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source ./scripts/env.sh
preset="${1:-debug}"
case "$preset" in debug|release|sanitize) ;; *) echo 'Usage: check.sh [debug|release|sanitize]' >&2; exit 2 ;; esac
./scripts/check-mcp.sh --config-only
while IFS= read -r -d '' source_file; do
    clang-format --dry-run --Werror "$source_file"
done < <(find include src tests apps -type f \( -name '*.cpp' -o -name '*.hpp' -o -name '*.mm' -o -name '*.metal' \) -print0)
cmake --preset "$preset"
cmake --build --preset "$preset"
sdk="$(xcrun --sdk macosx --show-sdk-path)"
while IFS= read -r -d '' source_file; do
    clang-tidy -p "build/$preset" --extra-arg="-isysroot$sdk" "$source_file"
done < <(find src tests apps -type f \( -name '*.cpp' -o -name '*.mm' \) -print0)
ctest --preset "$preset"
