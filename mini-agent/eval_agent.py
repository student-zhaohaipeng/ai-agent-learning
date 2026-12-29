"""企业级第 3 步：Agent 整体评测（不只评 RAG，评整个 Agent 干活靠不靠谱）。

指标：
- task_success_rate：答案含预期关键词的比例（任务做成没）
- tool_accuracy：该调的工具调了、不该调的没调的比例（工具选对没）
- avg_steps / avg_tool_calls：平均几轮模型调用、几次工具调用（绕不绕路）
- avg_seconds / total_tokens：延迟和成本（贵不贵、慢不慢）

用法：python eval_agent.py [--only kb-1,web-1]
结果：logs/agent_eval_<时间>.jsonl 明细 + logs/agent_eval_summary.json 汇总
"""

import json
import os
import sys
import time
from datetime import datetime

from langchain_core.messages import HumanMessage, SystemMessage

import mini_agent
import trace

HERE = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(HERE, "agent_eval_dataset.json")
LOG_DIR = os.path.join(HERE, "logs")


def run_case(case: dict) -> dict:
    started = time.time()
    thread_id = f"eval-{case['id']}-{int(started)}"
    with trace.start_trace(case["question"], thread_id):
        result = mini_agent.graph.invoke(
            {
                "messages": [
                    SystemMessage(content=mini_agent.SYSTEM_PROMPT),
                    HumanMessage(content=case["question"]),
                ]
            },
            {"configurable": {"thread_id": thread_id}},
        )
    messages = result["messages"]
    answer = str(messages[-1].content)

    tools_called: list[str] = []
    model_calls = 0
    total_tokens = 0
    for msg in messages:
        if getattr(msg, "type", "") == "ai":
            model_calls += 1
            for call in getattr(msg, "tool_calls", None) or []:
                tools_called.append(call["name"])
            usage = getattr(msg, "usage_metadata", None) or {}
            total_tokens += usage.get("total_tokens", 0)

    compact = answer.replace(" ", "").replace("　", "")
    success = all(kw.replace(" ", "") in compact for kw in case["expected_keywords"])
    tools_ok = all(t in tools_called for t in case["expected_tools"]) and not any(
        t in tools_called for t in case["forbidden_tools"]
    )
    return {
        "id": case["id"],
        "category": case["category"],
        "question": case["question"],
        "success": success,
        "tools_ok": tools_ok,
        "tools_called": tools_called,
        "model_calls": model_calls,
        "tool_calls": len(tools_called),
        "seconds": round(time.time() - started, 2),
        "tokens": total_tokens,
        "answer_preview": answer[:300],
    }


def main() -> None:
    cases = json.load(open(DATASET_PATH, encoding="utf-8"))
    if "--only" in sys.argv:
        wanted = set(sys.argv[sys.argv.index("--only") + 1].split(","))
        cases = [c for c in cases if c["id"] in wanted]

    rows = []
    for case in cases:
        print(f"\n=== {case['id']} [{case['category']}] {case['question']}")
        try:
            row = run_case(case)
        except Exception as e:
            row = {
                "id": case["id"],
                "category": case["category"],
                "question": case["question"],
                "success": False,
                "tools_ok": False,
                "error": str(e)[:300],
            }
        rows.append(row)
        print(
            f"success={row['success']} tools_ok={row['tools_ok']} "
            f"tools={row.get('tools_called')} seconds={row.get('seconds')}"
        )

    done = [r for r in rows if "seconds" in r]
    summary = {
        "cases": len(rows),
        "task_success_rate": round(sum(r["success"] for r in rows) / len(rows), 4),
        "tool_accuracy": round(sum(r["tools_ok"] for r in rows) / len(rows), 4),
        "avg_model_calls": round(sum(r["model_calls"] for r in done) / len(done), 2) if done else None,
        "avg_tool_calls": round(sum(r["tool_calls"] for r in done) / len(done), 2) if done else None,
        "avg_seconds": round(sum(r["seconds"] for r in done) / len(done), 2) if done else None,
        "total_tokens": sum(r["tokens"] for r in done),
    }
    os.makedirs(LOG_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(os.path.join(LOG_DIR, f"agent_eval_{stamp}.jsonl"), "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(os.path.join(LOG_DIR, "agent_eval_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n===== Agent 评测汇总 =====")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
