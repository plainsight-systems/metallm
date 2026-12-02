#!/usr/bin/env bash
# Source from repository scripts; does not modify the user's shell configuration.
if command -v brew >/dev/null 2>&1; then
    metallm_llvm_prefix="$(brew --prefix llvm@22)"
    if [[ -d "$metallm_llvm_prefix/bin" ]]; then
        export PATH="$metallm_llvm_prefix/bin:$PATH"
    fi
fi
