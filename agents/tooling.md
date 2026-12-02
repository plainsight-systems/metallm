# Tooling and MCP

Consult both corpora before substantive C++/Metal design, implementation, or
review. Query relevant rules and read the full entries relied on; do not load
whole corpora or turn guidance into extra process. If a server is unavailable,
report it and continue work that can be done reliably. Never claim consultation
that did not happen.

Streamable HTTP MCP services are configured for each agent client:

| Name | Endpoint | Purpose |
| --- | --- | --- |
| cpp-guidelines | http://127.0.0.1:7011 | C++ Core Guidelines corpus |
| cpp-performance | http://127.0.0.1:7015 | C++ performance corpus |

Codex reads .codex/config.toml; Claude reads .mcp.json; Gemini reads
.gemini/settings.json (httpUrl selects Streamable HTTP). Instruction wrappers
CLAUDE.md and GEMINI.md import AGENTS.md. Project trust/connection approval is
managed by the client; this repo does not override personal permission settings.

Run `./scripts/check-mcp.sh` to compare all three configurations, perform MCP
initialization, and discover required tools. `--config-only` checks files without
requiring local services. This does not prove a particular client has trusted or
loaded the project: inspect its MCP status after opening the repository.

The services run outside metallm. Setup is maintained in
https://github.com/plainsight-systems/mcp-servers. Start those services with their
documented configuration. Docker/plain TCP listeners require an HTTP bridge
if they are not already serving Streamable HTTP. Keep all three project endpoint
entries consistent if your installation uses different addresses.

Do not add secrets or machine-specific absolute tool paths to shared settings.
