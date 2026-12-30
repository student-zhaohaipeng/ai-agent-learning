"""M2：mini Agent —— M1 骨架 + checkpoint 持久化（SqliteSaver）。

M2 新增：每步 State 快照存进 checkpoints.db，进程重启后
用同一 thread_id 能恢复对话历史、接着聊。
运行：python mini_agent.py "问题" [thread_id]

对照 DeerFlow：
- State 笔记本        -> ThreadState 的简化版
- agent 节点调模型     -> make_lead_agent 组装的模型
- tools 节点执行工具   -> get_available_tools 收集的工具
- 条件路由             -> 模型决定调工具还是结束

运行前：
    pip install langgraph langchain-openai langgraph-checkpoint-sqlite
    把 DeepSeek Key 放进同目录 .env 文件，内容一行：DEEPSEEK_API_KEY=你的Key
    （.env 只在本地，不要发给任何人，不要进 git）

运行：
    python mini_agent.py "调研一下 LangGraph 是什么"
"""

import contextvars
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

import auth
import guard
import trace


# ---- 读 .env 里的 Key（不引入额外库，手动解析一行）----
def load_env():
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if os.path.exists(env_path):
        for line in open(env_path, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


load_env()


# ---- State：笔记本。messages 用 add_messages 合并（追加而不是覆盖）----
class State(TypedDict):
    messages: Annotated[list, add_messages]


# ---- 工具：真实搜索（Tavily）。Key 放 .env 的 TAVILY_API_KEY ----
# M5：从 mock 换真实搜索，工具签名不变，图一行不用改——这就是工具抽象的价值
import requests


@tool
def web_search(query: str, days: int = 0) -> str:
    """搜索网络获取最新信息。问题带时间范围时传 days：最近一周=7、今天=1、最近一个月=30；无时间要求不传或传 0。"""
    print(f"  [工具] web_search 被调用，关键词：{query}，days={days}")
    api_key = auth.user_key("tavily", "TAVILY_API_KEY")
    if not api_key:
        return "搜索失败：没有 Tavily Key（请在设置页填自己的 Key）"
    resp = requests.post(
        "https://api.tavily.com/search",
        json={
            "api_key": api_key,
            "query": query,
            "max_results": 5,
            "search_depth": "basic",
            # 时效过滤：带时间范围的问题只捞新结果（2026-12-30 修）
            **({"days": days, "topic": "news"} if days and days > 0 else {}),
        },
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    lines = []
    for i, r in enumerate(data.get("results", []), 1):
        date = r.get("published_date", "")
        lines.append(f"[{i}] {r['title']}" + (f"（{date}）" if date else "") + f"\n{r['url']}\n{r['content'][:500]}")
    return "\n\n".join(lines) if lines else "没有搜到结果"


@tool
def search_knowledge(query: str) -> str:
    """搜索内部知识库文档（公司制度、产品手册等）。问内部文档里的问题时调用，回答时标注来源文件。"""
    print(f"  [工具] search_knowledge 被调用，关键词：{query}")
    import rag  # 延迟导入：没建知识库时不影响其他工具

    collection = auth.knowledge_collection(auth.current_user_id.get())
    return guard.wrap_untrusted(rag.format_hits(rag.search(query, k=4, collection_name=collection)), "knowledge_base")


@tool
def write_report(filename: str, content: str) -> str:
    """把最终报告写入 outputs 文件夹。调研完成后调用。"""
    print(f"  [工具] write_report 被调用，文件：{filename}")
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
    os.makedirs(out_dir, exist_ok=True)
    # 只取文件名部分，防路径穿越（../ 之类）
    safe_name = os.path.basename(filename)
    path = os.path.join(out_dir, safe_name)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"报告已写入 outputs/{safe_name}（{len(content)} 字）"


# ---- 模型：DeepSeek 走 OpenAI 兼容接口 ----
def make_model(tools):
    """任意 OpenAI 兼容服务商：用户在设置页选服务商/模型，Key 用自己的。"""
    keys = auth.current_user_keys.get()
    return ChatOpenAI(
        model=keys.get("model") or os.environ.get("MODEL_NAME", "deepseek-chat"),
        base_url=keys.get("base_url") or os.environ.get("MODEL_BASE_URL", "https://api.deepseek.com"),
        api_key=auth.user_key("deepseek", "DEEPSEEK_API_KEY"),
    ).bind_tools(tools)  # 把工具说明书绑给模型，模型才知道能调什么


# ---- 组装一个 Agent 图（lead 和子 Agent 共用，工具列表不同）----
# 对照 DeerFlow：make_lead_agent 现拼，子 Agent 工具更窄
def build_agent_graph(tools, label, checkpointer=None):
    tools_by_name = {t.name: t for t in tools}

    def agent_node(state: State) -> dict:
        print(f"[节点 agent:{label}] 调用模型...")
        messages = state["messages"]
        # 上下文压缩：超过 24 条时保留系统提示 + 最近 20 条，中间折叠
        # 长会话不压缩会爆上下文窗口且 token 费线性涨；生产版用模型做摘要
        if len(messages) > 24:
            head = [m for m in messages[:2] if m.type == "system"]
            folded = len(messages) - len(head) - 20
            from langchain_core.messages import SystemMessage as _SM
            messages = head + [_SM(content=f"（此前 {folded} 条对话已折叠，关键结论以最近对话为准）")] + messages[-20:]
        with trace.span("model", label) as record:
            response = make_model(tools).invoke(messages)
            usage = getattr(response, "usage_metadata", None) or {}
            record["tokens"] = usage.get("total_tokens", 0)
            record["tool_calls"] = [c["name"] for c in (response.tool_calls or [])]
        if response.tool_calls:
            print(f"  [{label}] 模型决定调工具：{[c['name'] for c in response.tool_calls]}")
        else:
            print(f"  [{label}] 模型直接回复，不调工具")
        return {"messages": [response]}

    def tools_node(state: State) -> dict:
        last = state["messages"][-1]

        def run_one(call):
            tool_fn = tools_by_name[call["name"]]
            with trace.span("tool", call["name"], str(call["args"])):
                try:
                    output = tool_fn.invoke(call["args"])
                except Exception as e:  # 工具失败不崩流程，错误回填给模型改道
                    output = f"工具执行失败：{e}"
            return ToolMessage(content=str(output), tool_call_id=call["id"])

        # 多个工具调用并行执行（子 Agent 委派也在这里并行，解决串行慢）
        # copy_context 让 trace 上下文跟进子线程
        if len(last.tool_calls) > 1:
            with ThreadPoolExecutor(max_workers=len(last.tool_calls)) as pool:
                futures = [
                    pool.submit(contextvars.copy_context().run, run_one, call)
                    for call in last.tool_calls
                ]
                results = [f.result() for f in futures]
        else:
            results = [run_one(call) for call in last.tool_calls]
        return {"messages": results}

    def route_after_agent(state: State) -> str:
        last = state["messages"][-1]
        return "tools" if getattr(last, "tool_calls", None) else END

    builder = StateGraph(State)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tools_node)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", route_after_agent)
    builder.add_edge("tools", "agent")  # 工具结果回填后，再让模型看一遍（循环！）
    return builder.compile(checkpointer=checkpointer)


# ---- M3：子 Agent 委派。派子 Agent 本质是一次工具调用 ----
# 子 Agent 只有搜索工具（不能再派子 Agent，防套娃），独立上下文，只回摘要
subagent_graph = build_agent_graph([web_search], label="子Agent")


@tool
def task(description: str) -> str:
    """把一个子任务委派给子 Agent 独立完成，返回它的结论摘要。
    任务可以拆成独立子块时使用，每个子块调一次。"""
    print(f"  [委派] 派子 Agent，任务：{description}")
    result = subagent_graph.invoke(
        {
            "messages": [
                SystemMessage(content="你是一个调研子 Agent。用搜索工具查资料，最后只输出结论摘要，不要输出过程。"),
                HumanMessage(content=description),
            ]
        }
    )
    summary = result["messages"][-1].content
    print(f"  [委派] 子 Agent 返回摘要（{len(summary)} 字）")
    return summary


# ---- M2：checkpoint 存进 SQLite 文件，进程关了存档还在 ----
# 对照 DeerFlow：它存数据库，我们存本地文件，原理一样；
# 上线部署时换 PostgreSQL/MySQL（已记录）
def make_checkpointer():
    """本地 SQLite，上线设 DATABASE_URL 自动切 PostgreSQL（用户 2026-12-27 定）。"""
    load_env()
    database_url = os.environ.get("DATABASE_URL", "")
    if database_url:
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg_pool import ConnectionPool

        pool = ConnectionPool(database_url, kwargs={"autocommit": True})
        saver = PostgresSaver(pool)
        saver.setup()  # 首次建表，重复调用无副作用
        print("[checkpoint] PostgreSQL")
        return saver
    import sqlite3

    from langgraph.checkpoint.sqlite import SqliteSaver

    db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints.db")
    print("[checkpoint] SQLite（本地）")
    return SqliteSaver(sqlite3.connect(db_path, check_same_thread=False))


checkpointer = make_checkpointer()

SYSTEM_PROMPT = "你是一个调研助手（lead）。内部文档、公司制度、产品手册类问题先用 search_knowledge 查知识库，回答标注来源文件，知识库没有就明确说没有、不要编造；最新外部信息和通用技术概念用 web_search，不要为这类问题查内部知识库；只有问题明确涉及公司、内部文档、产品手册时才用 search_knowledge。同一轮不要重复调用同一工具查同一件事。任务能拆成独立子块时，用 task 工具委派子 Agent 分别调研，再汇总子 Agent 的摘要回答；简单问题直接搜索回答。回答必须基于检索结果，标注来源，不要编造检索结果里没有的数据。调研类任务完成后，用 write_report 把报告存成 Markdown 文件。用中文简洁回答。"

# lead 的工具 = 搜索 + 委派；子 Agent 的工具只有搜索
graph = build_agent_graph([web_search, search_knowledge, task, write_report], label="lead", checkpointer=checkpointer)


if __name__ == "__main__":
    question = sys.argv[1] if len(sys.argv) > 1 else "调研一下 LangGraph 是什么"
    thread_id = sys.argv[2] if len(sys.argv) > 2 else "task-1"
    config = {"configurable": {"thread_id": thread_id}}

    # 先看这个 thread 有没有历史存档（证明恢复生效）
    history = list(graph.get_state_history(config))
    print(f"thread_id={thread_id}，已有 checkpoint 存档 {len(history)} 份")
    print(f"问题：{question}\n")

    with trace.start_trace(question, thread_id):
        result = graph.invoke(
            {
                "messages": [
                    SystemMessage(content=SYSTEM_PROMPT),
                    HumanMessage(content=question),
                ]
            },
            config,
        )
    print("\n=== 最终回答 ===")
    print(result["messages"][-1].content)

    history = list(graph.get_state_history(config))
    print(f"\n跑完后 checkpoint 存档共 {len(history)} 份，笔记本里消息 {len(result['messages'])} 条")
