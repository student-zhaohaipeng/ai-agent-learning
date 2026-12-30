"""把 mini-agent 的知识库搜索暴露为 MCP Server（stdio, JSON-RPC）。

MCP（Model Context Protocol）是工具接入的标准协议：任何支持 MCP 的
客户端（Cursor、Claude Code、自己的 Agent）都能发现并调用这里的工具，
不用为每个客户端写适配。手写最小协议实现：initialize / tools/list / tools/call。

运行：python mcp_server.py（stdio 通信，不要往 stdout 打日志）
"""

import json
import sys

TOOLS = [
    {
        "name": "search_knowledge",
        "description": "搜索内部知识库文档（公司制度、产品手册等），返回带来源的片段",
        "inputSchema": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "检索问题"}},
            "required": ["query"],
        },
    }
]


def handle(req: dict) -> dict | None:
    method = req.get("method", "")
    req_id = req.get("id")
    if method == "initialize":
        result = {
            "protocolVersion": "2024-11-05",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "mini-agent", "version": "1.0.0"},
        }
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        params = req.get("params", {})
        if params.get("name") != "search_knowledge":
            return {"jsonrpc": "2.0", "id": req_id,
                    "error": {"code": -32602, "message": "unknown tool"}}
        import rag

        query = params.get("arguments", {}).get("query", "")
        text = rag.format_hits(rag.search(query, k=4))
        result = {"content": [{"type": "text", "text": text}]}
    elif method.startswith("notifications/"):
        return None
    else:
        return {"jsonrpc": "2.0", "id": req_id,
                "error": {"code": -32601, "message": f"method not found: {method}"}}
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            resp = handle(json.loads(line))
        except Exception as e:  # 单条出错不退出，协议层返回 error
            resp = {"jsonrpc": "2.0", "id": None,
                    "error": {"code": -32603, "message": str(e)}}
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
