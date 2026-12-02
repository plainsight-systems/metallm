# Contributing

metallm is currently not accepting external contributions. Please do not open
pull requests. We may revisit this policy when the project opens to public
contributions.

## Maintainer workflow

Read AGENTS.md for project conventions and docs/development/README.md for setup.
Keep changes focused and run the checks relevant to the change. Report which
checks ran and any missing hardware or oracle access.

CI runs unit tests only. GPU and external-oracle checks must pass locally before
pushing; CI does not replace them. If required hardware or oracle access is
unavailable, do not push.

Inference validation uses an existing engine as an external oracle. Do not build
a second CPU inference implementation or CPU reference kernels for validation.
Add useful component tests when behavior warrants them. Benchmark performance
changes with consistent inputs and record the machine and build configuration.

Code and configuration follow LICENSE-CODE; documentation and original content
follow LICENSE-CONTENT. Preserve upstream notices for third-party material.
