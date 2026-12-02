#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source ./scripts/env.sh
[[ "$(uname -s)" == Darwin && "$(uname -m)" == arm64 ]] || {
    echo 'Expected macOS arm64.' >&2
    exit 1
}
for tool in cmake ninja clang-format clang-tidy clangd python3; do
    command -v "$tool" >/dev/null || { echo "Missing $tool; run scripts/bootstrap.sh" >&2; exit 1; }
done
xcode-select -p
xcrun --sdk macosx --show-sdk-version
if ! xcrun --sdk macosx --find metal; then
    echo 'Install Metal with: xcodebuild -downloadComponent MetalToolchain' >&2
    exit 1
fi
xcrun --sdk macosx --find metallib
/usr/bin/clang++ --version
cmake --version
ninja --version
clang-tidy --version
python3 -c 'import sys; assert sys.version_info >= (3, 11), "Python 3.11+ required"'
echo 'Development tools available. Run scripts/check.sh debug, then ctest --preset gpu-debug.'
