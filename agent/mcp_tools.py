"""
agent/mcp_tools.py - the same graph tools as agent/tools.py, but every call goes through the TigerGraph MCP server
(https://github.com/tigergraph/tigergraph-mcp, `pip install tigergraph-mcp`).

The server is started as a stdio subprocess (`python -m tigergraph_mcp --env-file .env`), which reads the same TG_*
settings from .env. The agent calls its tools:
  tigergraph__run_installed_query   -> our installed GSQL queries in gsql/queries/
  tigergraph__get_node              -> a single Transaction vertex
MCPGraphTools subclasses GraphTools and overrides only the transport, so agent/detectors.py is unchanged and each
call is still recorded in .calls for the answer files' tool_calls / latency_s.

The MCP SDK is async and the detectors are sync, so one event loop runs in a background thread for the session.
"""
import asyncio, json, os, re, threading, time
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from agent.tools import GraphTools, ROOT, ts

RUN_INSTALLED_QUERY = "tigergraph__run_installed_query"
GET_NODE = "tigergraph__get_node"
WCC_NAME_FILE = ROOT / "derived" / "wcc_query.json"


class _Loop:
    """An asyncio loop in a background thread, so sync code can drive the async MCP session."""

    def __init__(self):
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()

    def run(self, coro, timeout=600):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout)


def _payload(result):
    """MCP tool result -> the data the TigerGraph tool returned (structured content, else its ```json block)."""
    text = "\n".join(c.text for c in getattr(result, "content", []) if getattr(c, "type", "") == "text")
    # isError FIRST: a failed call also carries structuredContent, and returning that silently turns a dead
    # graph into empty evidence - a detector would simply not fire instead of the caller seeing the failure.
    if getattr(result, "isError", False):
        raise RuntimeError(f"MCP tool error: {text[:400] or str(getattr(result, 'structuredContent', ''))[:400]}")
    data = getattr(result, "structuredContent", None)
    if isinstance(data, dict) and data:
        return data.get("data", data)
    blocks = re.findall(r"```json\s*(.*?)```", text, re.S)
    for b in reversed(blocks):
        try:
            return json.loads(b)
        except json.JSONDecodeError:
            continue
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"text": text}


class MCPGraphTools(GraphTools):
    def __init__(self, graph=None, env_file=ROOT / ".env", command=None):
        self.graph = graph or os.environ.get("TG_GRAPH", "FraudGraph")
        self.calls = []
        self._conn = None                      # only used to look up the generated WCC query name once
        self._loop = _Loop()
        # the package installs a console script (entry point tigergraph_mcp.main:main); it has no __main__ module
        params = StdioServerParameters(
            command=command or "python",
            args=["-c", "from tigergraph_mcp.main import main; main()",
                  "--env-file", str(env_file), "--transport", "stdio"],
            env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        self._ctx = stdio_client(params)
        read, write = self._loop.run(self._ctx.__aenter__())
        self._session_ctx = ClientSession(read, write)
        self.session = self._loop.run(self._session_ctx.__aenter__())
        self._loop.run(self.session.initialize())
        self.tool_names = [t.name for t in self._loop.run(self.session.list_tools()).tools]
        missing = {RUN_INSTALLED_QUERY, GET_NODE} - set(self.tool_names)
        if missing:
            raise RuntimeError(f"TigerGraph MCP server is missing {sorted(missing)}; tools: {self.tool_names[:10]}")

    # ------------------------------------------------------------------ transport
    def _call_tool(self, name, args):
        return _payload(self._loop.run(self.session.call_tool(name, args)))

    def _run(self, query, params):
        """Same contract as GraphTools._run: returns TigerGraph's list of result blocks."""
        t0 = time.time()
        flat = {k: (list(v) if isinstance(v, (tuple, set)) else v) for k, v in params.items()}
        # VERTEX<T> params: a 1-element list is the JSON form of pyTigerGraph's required 1-tuple; a plain
        # string makes it retry the call over GET (two requests per query)
        flat = {k: ([v] if k in ("card", "txn") and isinstance(v, str) else v) for k, v in flat.items()}
        data = self._call_tool(RUN_INSTALLED_QUERY, {"graph_name": self.graph, "query_name": query, "params": flat})
        self.calls.append((f"mcp:{query}", flat, round(time.time() - t0, 2)))
        if isinstance(data, dict):
            data = data.get("results", data.get("result", [data]))
        return data if isinstance(data, list) else [data]

    def get_transaction(self, txn_id):
        t0 = time.time()
        data = self._call_tool(GET_NODE, {"graph_name": self.graph, "vertex_type": "Transaction",
                                          "vertex_id": str(txn_id)})
        self.calls.append(("mcp:get_node:Transaction", {"id": txn_id}, round(time.time() - t0, 2)))
        attrs = data.get("attributes", data) if isinstance(data, dict) else {}
        if "ts" not in attrs:                    # e.g. the MCP server died mid-run: fail loudly, not with a KeyError
            raise RuntimeError(f"MCP get_node returned no Transaction attributes for {txn_id}: {str(data)[:200]}")
        return {"id": str(txn_id), **attrs}

    def _run_wcc(self):
        return self._run(self._wcc_query(), {"print_limit": 1_000_000, "print_results": True,
                                             "result_attribute": "", "file_path": ""})

    def _wcc_query(self):
        """The generated GDBMS_ALGO wcc query name, cached so the MCP path needs no GSQL connection."""
        if getattr(self, "_wcc_name", None):
            return self._wcc_name
        if WCC_NAME_FILE.exists():
            self._wcc_name = json.loads(WCC_NAME_FILE.read_text())["name"]
            return self._wcc_name
        name = super()._wcc_query()                # falls back to GSQL once, then caches for later MCP runs
        WCC_NAME_FILE.write_text(json.dumps({"name": name}))
        return name

    @property
    def conn(self):                                # only for the one-off WCC lookup above
        if self._conn is None:
            from agent.tools import connect
            self._conn = connect()
        return self._conn

    @conn.setter
    def conn(self, value):
        self._conn = value

    def close(self):
        try:
            self._loop.run(self._session_ctx.__aexit__(None, None, None))
            self._loop.run(self._ctx.__aexit__(None, None, None))
        except Exception:
            pass
