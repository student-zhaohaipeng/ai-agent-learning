"""最小 MCP Client：连 stdio MCP Server，把它的工具包装成 LangChain tool。

演示 Agent 侧如何接入 MCP：启动子进程 → initialize → tools/list 发现工具
→ 每个工具生成一个 @tool，模型调用时转发 tools/call。
生产环境可用官方 mcp SDK，这里手写是为了看清协议本身。
"""

import json
import subprocess
import threading

from langchain_core.tools import StructuredTool


class MCPClient:
    def __init__(self, command: list[str]):
        self.proc = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        )
        self._id = 0
        self._lock = threading.Lock()
        self._call("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "mini-agent", "version": "1.0.0"},
        })

    def _call(self, method: str, params: dict) -> dict:
        with self._lock:
            self._id += 1
            req = {"jsonrpc": "2.0", "id": self._id, "method": method, "params": params}
            self.proc.stdin.write(json.dumps(req) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
            resp = json.loads(line)
            if "error" in resp:
                raise RuntimeError(resp["error"].get("message", "mcp error"))
            return resp["result"]

    def list_tools(self) -> list[dict]:
        return self._call("tools/list", {})["tools"]

    def call_tool(self, name: str, arguments: dict) -> str:
        result = self._call("tools/call", {"name": name, "arguments": arguments})
        return "\n".join(
            c.get("text", "") for c in result.get("content", []) if c.get("type") == "text"
        )

    def as_langchain_tools(self) -> list:
        tools = []
        for spec in self.list_tools():
            name = spec["name"]

            def _run(query: str, _name=name) -> str:
                return self.call_tool(_name, {"query": query})

            tools.append(
                StructuredTool.from_function(
                    func=_run, name=name, description=spec.get("description", "")
                )
            )
        return tools
