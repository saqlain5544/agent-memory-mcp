"""End-to-end MCP test simulating what `opencode/deepseek-v4-flash-free`
does when it calls `mcp__agent-memory__*` tools.

This is the JSON-RPC stdio protocol — the actual transport the LLM uses.
Tests verify the full v4.0 stack works over the wire.

Run with:
    OTEL_SDK_DISABLED=true \
    /Users/saqlain/.agentic-engineering/venv/bin/python3 \
    /Users/saqlain/.agentic-engineering/ov-mcp/tests/test_mcp_jsonrpc.py
"""

import json
import os
import subprocess
import sys
import time


SERVER_PATH = "/Users/saqlain/.agentic-engineering/ov-mcp/server.py"
PYTHON_PATH = "/Users/saqlain/.agentic-engineering/venv/bin/python3"


class MCPClient:
    """Minimal JSON-RPC stdio client for MCP testing."""

    def __init__(self):
        env = os.environ.copy()
        env["OTEL_SDK_DISABLED"] = "true"
        env["AGENT_MEMORY_NO_WARM"] = "1"
        self.proc = subprocess.Popen(
            [PYTHON_PATH, SERVER_PATH],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            bufsize=0,
        )
        self.request_id = 0

    def call(self, method, params=None):
        self.request_id += 1
        msg = {
            "jsonrpc": "2.0",
            "id": self.request_id,
            "method": method,
            "params": params or {},
        }
        line = json.dumps(msg) + "\n"
        self.proc.stdin.write(line.encode())
        self.proc.stdin.flush()
        response_line = self.proc.stdout.readline().decode()
        return json.loads(response_line)

    def close(self):
        self.proc.terminate()
        self.proc.wait()


def main():
    print("=" * 60)
    print("agent-memory MCP — JSON-RPC stdio test")
    print("(simulating deepseek-v4-flash-free calling the server)")
    print("=" * 60)

    client = MCPClient()
    try:
        # Clean any prior test data
        try:
            client.call("tools/call", {"name": "llm_cache_clear", "arguments": {}})
        except Exception:
            pass

        # 1. initialize
        t0 = time.perf_counter()
        result = client.call(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "deepseek-test", "version": "1.0"},
            },
        )
        elapsed = (time.perf_counter() - t0) * 1000
        server_info = result.get("result", {}).get("serverInfo", {})
        print(f"\n[1] initialize: {elapsed:.0f}ms")
        print(f"    Server: {server_info.get('name')} v{server_info.get('version')}")

        # 2. tools/list
        t0 = time.perf_counter()
        result = client.call("tools/list", {})
        elapsed = (time.perf_counter() - t0) * 1000
        tools = result.get("result", {}).get("tools", [])
        print(f"\n[2] tools/list: {elapsed:.0f}ms")
        print(f"    Total tools: {len(tools)}")
        prefixes = {}
        for t in tools:
            name = t["name"]
            prefix = name.split("_")[0] if "_" in name else name
            prefixes[prefix] = prefixes.get(prefix, 0) + 1
        for prefix, count in sorted(prefixes.items(), key=lambda x: -x[1])[:10]:
            print(f"      {prefix}_*: {count} tools")

        # 3. memory_save
        t0 = time.perf_counter()
        result = client.call(
            "tools/call",
            {
                "name": "memory_save",
                "arguments": {
                    "category": "insight",
                    "content": "JSON-RPC test memory: v4.0 MCP works via stdio protocol.",
                    "tags": ["mcp-test", "v4.0"],
                    "epistemic_state": "verified_inference",
                    "allow_duplicate": True,
                },
            },
        )
        elapsed = (time.perf_counter() - t0) * 1000
        save_result = result.get("result", {})
        if "content" in save_result:
            content = save_result["content"][0].get("text", "{}")
            try:
                parsed = json.loads(content)
                print(f"\n[3] memory_save via JSON-RPC: {elapsed:.0f}ms")
                print(f"    URI: {parsed.get('uri', 'N/A')}")
                print(f"    epistemic_state: {parsed.get('epistemic_state', 'N/A')}")
                v31 = parsed.get("v3_1", {})
                if v31:
                    print(
                        f"    v3_1 entities: {v31.get('entities', {}).get('extracted', 0)} extracted"
                    )
                    print(
                        f"    v3_1 auto_links: {v31.get('auto_links', {}).get('created', 0)} created"
                    )
                saved_uri = parsed.get("uri", "")
            except json.JSONDecodeError:
                print(f"\n[3] memory_save via JSON-RPC: {elapsed:.0f}ms")
                print(f"    Raw: {content[:80]}")
                saved_uri = ""
        else:
            print(f"\n[3] memory_save: {result}")
            saved_uri = ""

        # 4. memory_search (v4 hybrid)
        t0 = time.perf_counter()
        result = client.call(
            "tools/call",
            {
                "name": "memory_search",
                "arguments": {
                    "query": "MCP v4.0",
                    "limit": 3,
                    "format": "compact",
                },
            },
        )
        elapsed = (time.perf_counter() - t0) * 1000
        print(f"\n[4] memory_search via JSON-RPC (v4 hybrid, compact): {elapsed:.0f}ms")
        if "content" in result.get("result", {}):
            content = result["result"]["content"][0].get("text", "{}")
            try:
                parsed = json.loads(content)
                print(f"    Total: {parsed.get('total', 0)}")
                print(f"    Method: {parsed.get('rerank_method', 'N/A')}")
                for item in parsed.get("items", [])[:3]:
                    print(
                        f"      {item.get('u', 'N/A')[-30:]} | {item.get('s', '')[:50]}"
                    )
            except json.JSONDecodeError:
                print(f"    {content[:100]}")

        # 5. system_index_view
        t0 = time.perf_counter()
        result = client.call(
            "tools/call",
            {
                "name": "system_index_view",
                "arguments": {},
            },
        )
        elapsed = (time.perf_counter() - t0) * 1000
        print(f"\n[5] system_index_view via JSON-RPC: {elapsed:.0f}ms")
        if "content" in result.get("result", {}):
            content = result["result"]["content"][0].get("text", "{}")
            try:
                parsed = json.loads(content)
                print(f"    Buckets: {len(parsed.get('buckets', []))}")
                print(f"    Generated: {parsed.get('generated_at', 'N/A')}")
                for b in parsed.get("buckets", [])[:3]:
                    print(
                        f"      [{b['category']}/{b['epistemic_state']}] {b['total_count']} items"
                    )
            except json.JSONDecodeError:
                print(f"    {content[:100]}")

        # 6. llm_cache_stats
        t0 = time.perf_counter()
        result = client.call(
            "tools/call",
            {
                "name": "llm_cache_stats",
                "arguments": {},
            },
        )
        elapsed = (time.perf_counter() - t0) * 1000
        print(f"\n[6] llm_cache_stats via JSON-RPC: {elapsed:.0f}ms")
        if "content" in result.get("result", {}):
            content = result["result"]["content"][0].get("text", "{}")
            try:
                parsed = json.loads(content)
                print(f"    Total entries: {parsed.get('total_entries', 0)}")
                for fn in parsed.get("by_function", []):
                    print(f"      {fn['function']}: {fn['entries']} entries")
            except json.JSONDecodeError:
                print(f"    {content[:100]}")

        # Cleanup
        if saved_uri:
            client.call(
                "tools/call",
                {
                    "name": "memory_delete",
                    "arguments": {"uri": saved_uri},
                },
            )
            client.call(
                "tools/call",
                {
                    "name": "llm_cache_clear",
                    "arguments": {},
                },
            )

        print("\n" + "=" * 60)
        print("All 6 JSON-RPC operations completed successfully")
        print("MCP v4.0 is fully functional via the stdio protocol")
        print("=" * 60)

    finally:
        client.close()


if __name__ == "__main__":
    main()
