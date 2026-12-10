# Local model store

This ignored directory is the default model store for development builds of the
CLI and server. Select another location through the library's `model_directory`
setting, the CLI's `--model-dir` option, or the web UI; release builds require an
explicit location. The store contains staging files, original artifacts, and
derived execution assets.

Record immutable model revisions in oracle and benchmark configuration. Weights
retain their upstream licenses.
