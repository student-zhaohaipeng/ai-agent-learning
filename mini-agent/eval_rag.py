"""RAG 评测：检索质量 + 回答质量，指标落日志。

检索指标（只看检索，不调聊天模型，便宜）：
- Recall@k：该找的文档在不在前 k 条里（找全了没）
- Precision@k：前 k 条里相关条数占比（噪声多不多）
- MRR：第一个相关结果排名的倒数平均（相关结果排得靠不靠前）
- Hit@1：第一条就对的比例

回答指标（--with-answer 时调 DeepSeek 生成 + 裁判打分）：
- accuracy：答案是否包含期望关键词（粗粒度正确率）
- faithfulness：裁判判断答案是否只基于检索内容（0-1，忠实度）
- hallucination_rate：裁判判断出现编造的比例（幻觉率）
- unanswerable_correct：文档里没有的问题，是否老实说不知道

运行：
    python eval_rag.py                 # 只测检索
    python eval_rag.py --with-answer   # 检索 + 回答全测（花少量 DeepSeek 额度）
结果打印汇总，并写 logs/rag_eval_<时间>.jsonl 明细 + logs/rag_eval_summary.json
"""

import json
import os
import sys
import time

import requests

import rag

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
K = 4


def deepseek_chat(prompt: str) -> str:
    api_key = os.environ.get("DEEPSEEK_API_KEY", "")
    if not api_key:
        raise RuntimeError(".env 里没有 DEEPSEEK_API_KEY")
    resp = requests.post(
        "https://api.deepseek.com/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": "deepseek-chat",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        },
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def answer_with_context(question: str, hits: list[dict]) -> str:
    context = rag.format_hits(hits)
    return deepseek_chat(
        "只根据下面检索到的文档内容回答问题，标注来源文件。"
        "文档里没有的信息就明确说「文档中没有相关信息」，不要编造。\n\n"
        f"文档内容：\n{context}\n\n问题：{question}"
    )


def judge(question: str, hits: list[dict], answer: str) -> dict:
    """裁判模型打分：忠实度 + 是否幻觉。只输出 JSON。"""
    context = rag.format_hits(hits)
    raw = deepseek_chat(
        "你是 RAG 评测裁判。判断回答是否只基于文档内容。\n"
        "只输出 JSON，不要其他文字，格式："
        '{"faithfulness": 0到1的小数, "hallucination": true或false, "reason": "一句话理由"}\n\n'
        f"文档内容：\n{context}\n\n问题：{question}\n\n回答：{answer}"
    )
    try:
        start, end = raw.index("{"), raw.rindex("}") + 1
        return json.loads(raw[start:end])
    except Exception:
        return {"faithfulness": None, "hallucination": None, "reason": f"裁判输出无法解析：{raw[:100]}"}


def main():
    with_answer = "--with-answer" in sys.argv
    dataset = json.load(open(os.path.join(BASE_DIR, "eval_dataset.json"), encoding="utf-8"))
    rows = []
    for case in dataset:
        started = time.time()
        hits = rag.search(case["question"], k=K)
        sources = [h["source"] for h in hits]
        row = {
            "question": case["question"],
            "answerable": case["answerable"],
            "expected_source": case["expected_source"],
            "retrieved_sources": sources,
            "top_score": hits[0]["score"] if hits else None,
            "seconds": round(time.time() - started, 3),
        }
        if case["answerable"]:
            relevant = [s == case["expected_source"] for s in sources]
            row["recall_at_k"] = 1.0 if any(relevant) else 0.0
            row["precision_at_k"] = round(sum(relevant) / len(sources), 4) if sources else 0.0  # 分母为实际返回条数（阈值过滤后可少于 k）
            row["hit_at_1"] = 1.0 if relevant and relevant[0] else 0.0
            row["mrr"] = next((round(1 / (i + 1), 4) for i, r in enumerate(relevant) if r), 0.0)
        if with_answer:
            answer = answer_with_context(case["question"], hits)
            row["answer"] = answer
            if case["answerable"]:
                # 去空格再匹配：「10 天」和「10天」是同一个答案，不算错
                compact = answer.replace(" ", "").replace("　", "")
                row["accuracy"] = (
                    1.0
                    if all(kw.replace(" ", "") in compact for kw in case["expected_keywords"])
                    else 0.0
                )
            else:
                row["unanswerable_correct"] = (
                    1.0 if ("没有" in answer or "不知道" in answer or "未提及" in answer) else 0.0
                )
            verdict = judge(case["question"], hits, answer)
            row["faithfulness"] = verdict.get("faithfulness")
            row["hallucination"] = verdict.get("hallucination")
            row["judge_reason"] = verdict.get("reason", "")
        rows.append(row)
        print(f"✓ {case['question']} -> {sources}")

    def avg(key, subset):
        vals = [r[key] for r in subset if r.get(key) is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    summary = {
        "k": K,
        "cases": len(rows),
        "with_answer": with_answer,
        "recall_at_k": avg("recall_at_k", answerable),
        "precision_at_k": avg("precision_at_k", answerable),
        "hit_at_1": avg("hit_at_1", answerable),
        "mrr": avg("mrr", answerable),
        "avg_search_seconds": avg("seconds", rows),
    }
    if with_answer:
        hall = [r["hallucination"] for r in rows if r.get("hallucination") is not None]
        summary.update(
            {
                "accuracy": avg("accuracy", answerable),
                "faithfulness": avg("faithfulness", rows),
                "hallucination_rate": round(sum(1 for h in hall if h) / len(hall), 4) if hall else None,
                "unanswerable_correct_rate": avg("unanswerable_correct", unanswerable),
            }
        )

    os.makedirs(rag.LOG_DIR, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    detail_path = os.path.join(rag.LOG_DIR, f"rag_eval_{stamp}.jsonl")
    with open(detail_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(rag.LOG_DIR, "rag_eval_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n=== 评测汇总 ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"明细日志：{detail_path}")


if __name__ == "__main__":
    main()
