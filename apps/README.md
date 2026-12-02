# Applications

- `cli/`: command-line interface to the native library.
- `server/`: local HTTP and streaming interface to the native library.
- `web/`: browser interface to the local server.

Inference belongs in the shared native library. The server binds to loopback by
default. The public project website lives separately in `site/`.
