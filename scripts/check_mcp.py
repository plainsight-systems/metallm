#!/usr/bin/env python3
"""Check the three client configurations and MCP protocol/tool discovery."""
import argparse
import json
from pathlib import Path
import sys
import tomllib
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_SERVERS = {"cpp-guidelines", "cpp-performance"}
REQUIRED_TOOLS = {"search_guidelines", "get_guideline"}


def configurations():
    codex = tomllib.loads((ROOT / ".codex/config.toml").read_text())["mcp_servers"]
    claude = json.loads((ROOT / ".mcp.json").read_text())["mcpServers"]
    gemini = json.loads((ROOT / ".gemini/settings.json").read_text())["mcpServers"]
    urls = {}
    for name in sorted(REQUIRED_SERVERS):
        values = (codex[name]["url"], claude[name]["url"], gemini[name]["httpUrl"])
        if len(set(values)) != 1 or claude[name]["type"] != "http":
            raise ValueError(f"{name}: configurations disagree or use the wrong transport")
        urls[name] = values[0]
    print("Codex, Claude, and Gemini MCP configurations agree.")
    return urls


def discover(name, url):
    headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}

    def send(message):
        request = urllib.request.Request(url, json.dumps(message).encode(), headers, method="POST")
        with urllib.request.urlopen(request, timeout=15) as response:
            if session := response.headers.get("Mcp-Session-Id"):
                headers["Mcp-Session-Id"] = session
            if "id" not in message:
                return None
            if "text/event-stream" in response.headers.get("Content-Type", ""):
                data = []
                for raw in response:
                    line = raw.decode().rstrip("\r\n")
                    if line.startswith("data:"):
                        data.append(line[5:].lstrip())
                    elif not line and data:
                        payload = "\n".join(data)
                        data = []
                        if not payload.strip():
                            continue
                        result = json.loads(payload)
                        if result.get("id") == message["id"]:
                            break
                else:
                    raise ValueError(f"{name}: MCP stream ended without a response")
            else:
                result = json.load(response)
        if result.get("id") != message["id"] or "error" in result:
            raise ValueError(f"{name}: unexpected MCP response: {result}")
        return result["result"]

    init = send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2024-11-05", "capabilities": {},
        "clientInfo": {"name": "metallm-check", "version": "0.1.0"}}})
    headers["MCP-Protocol-Version"] = init["protocolVersion"]
    send({"jsonrpc": "2.0", "method": "notifications/initialized"})
    names = set()
    params = {}
    request_id = 2
    while True:
        result = send({"jsonrpc": "2.0", "id": request_id, "method": "tools/list", "params": params})
        names.update(tool["name"] for tool in result["tools"])
        if not result.get("nextCursor"):
            break
        params = {"cursor": result["nextCursor"]}
        request_id += 1
    if missing := REQUIRED_TOOLS - names:
        raise ValueError(f"{name}: missing tools {sorted(missing)}")
    print(f"{name}: initialized; required tools discovered at {url}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-only", action="store_true")
    args = parser.parse_args()
    try:
        urls = configurations()
    except (OSError, ValueError, KeyError) as error:
        print(f"MCP configuration failed: {error}", file=sys.stderr)
        return 1
    failures = 0
    if not args.config_only:
        for name, url in urls.items():
            try:
                discover(name, url)
            except (OSError, ValueError, KeyError) as error:
                print(f"{name}: {error}", file=sys.stderr)
                failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
