#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source ./scripts/env.sh
while IFS= read -r -d '' source_file; do
    clang-format -i "$source_file"
done < <(find include src tests apps benchmarks -type f \( -name '*.cpp' -o -name '*.hpp' -o -name '*.mm' -o -name '*.metal' \) -print0)
