"""企业级第 2 步：标准 RAG（切块 -> 向量化 -> 向量库 -> 混合检索 -> 重排）。

链路：
1. ingest：读 knowledge/ 下的 .md/.txt/.pdf，按标题/段落切块（500 字，重叠 80 字）
2. embedding：硅基流动 BAAI/bge-m3（OpenAI 兼容接口，1024 维）
3. 向量库：ChromaDB 持久化到 vector_db/（余弦相似度，upsert 防重复）
4. search：向量检索 + BM25 关键词检索，RRF 融合 -> bge-reranker 重排 -> 带来源返回
   相似度阈值门控：最高向量相似度低于阈值判定知识库没有，直接返回空

密钥只从环境变量 / .env 读，代码和日志里永远不出现 Key 本身。
.env 需要一行：SILICONFLOW_API_KEY=你的Key

运行：
    pip install chromadb requests
    python rag.py ingest            # 建/更新知识库
    python rag.py search "怎么请假"  # 试检索
    python rag.py stats             # 看库里有多少块
"""

import hashlib
import json
import math
import os
import re
import sys
import threading
import time

import requests

import auth

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KNOWLEDGE_DIR = os.path.join(BASE_DIR, "knowledge")
VECTOR_DB_DIR = os.path.join(BASE_DIR, "vector_db")
LOG_DIR = os.path.join(BASE_DIR, "logs")
COLLECTION_NAME = "mini_agent_knowledge"

EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-m3")
EMBEDDING_BASE_URL = os.environ.get(
    "EMBEDDING_BASE_URL", "https://api.siliconflow.cn/v1"
)
SCORE_THRESHOLD = float(os.environ.get("RAG_SCORE_THRESHOLD", "0.55"))
CANDIDATE_K = 10  # 粗筛候选数，融合+重排后截到 k
RERANK_MODEL = os.environ.get("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
RERANK_THRESHOLD = float(os.environ.get("RAG_RERANK_THRESHOLD", "0.1"))
CACHE_TTL = float(os.environ.get("RAG_CACHE_TTL", "3600"))  # 检索缓存秒数，0=关闭
CHUNK_SIZE = 500
CHUNK_OVERLAP = 80
EMBED_BATCH = 32


def load_env():
    """手动解析同目录 .env（和 mini_agent.py 同一写法，不引额外库）。"""
    env_path = os.path.join(BASE_DIR, ".env")
    if os.path.exists(env_path):
        for line in open(env_path, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


load_env()


def log_event(kind: str, payload: dict):
    """结构化日志：一行一个 JSON，方便以后查准确率/耗时。绝不记 Key。"""
    os.makedirs(LOG_DIR, exist_ok=True)
    record = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "kind": kind, **payload}
    path = os.path.join(LOG_DIR, f"rag_{kind}.jsonl")
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---- 向量化：硅基流动 embedding 接口（OpenAI 兼容）----
def embed_texts(texts: list[str]) -> list[list[float]]:
    api_key = auth.user_key("siliconflow", "SILICONFLOW_API_KEY")
    if not api_key:
        raise RuntimeError("没有硅基流动 Key（请在设置页填自己的 Key）")
    vectors: list[list[float]] = []
    for start in range(0, len(texts), EMBED_BATCH):
        batch = texts[start : start + EMBED_BATCH]
        last_err = None
        for attempt in range(3):  # 失败重试 3 次，间隔递增
            try:
                resp = requests.post(
                    f"{EMBEDDING_BASE_URL}/embeddings",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": EMBEDDING_MODEL,
                        "input": batch,
                        "encoding_format": "float",
                    },
                    timeout=60,
                )
                resp.raise_for_status()
                data = sorted(resp.json()["data"], key=lambda d: d["index"])
                vectors.extend(d["embedding"] for d in data)
                break
            except Exception as e:  # 网络抖动/限流时重试，不直接崩
                last_err = e
                time.sleep(2 * (attempt + 1))
        else:
            raise RuntimeError(f"embedding 接口连续失败：{last_err}")
    return vectors


# ---- 切块：先按标题分节，再按段落打包，超长段落硬切并保留重叠 ----
# 检索缓存：相同问题直接返回上次结果，跳过 embedding/向量查询/重排
# 企业里换 Redis 做跨进程共享；本地学习用内存字典，原理一样
_search_cache: dict[tuple[str, int], tuple[float, list[dict]]] = {}
_cache_lock = threading.Lock()


def _cache_get(query: str, k: int) -> list[dict] | None:
    if CACHE_TTL <= 0:
        return None
    key = (query.strip(), k)
    with _cache_lock:
        entry = _search_cache.get(key)
        if entry and time.time() - entry[0] < CACHE_TTL:
            return [dict(h) for h in entry[1]]
        _search_cache.pop(key, None)
    return None


def _cache_put(query: str, k: int, hits: list[dict]) -> None:
    if CACHE_TTL <= 0:
        return
    with _cache_lock:
        _search_cache[(query.strip(), k)] = (time.time(), [dict(h) for h in hits])


def clear_cache() -> None:
    with _cache_lock:
        _search_cache.clear()


def chunk_document(text: str, source: str) -> list[dict]:
    sections: list[tuple[str, str]] = []  # (标题, 正文)
    heading, buf = "", []
    for line in text.splitlines():
        if line.startswith("#"):
            if buf:
                sections.append((heading, "\n".join(buf).strip()))
            heading, buf = line.lstrip("#").strip(), []
        else:
            buf.append(line)
    if buf:
        sections.append((heading, "\n".join(buf).strip()))

    chunks = []
    for heading, body in sections:
        if not body:
            continue
        # 段落打包：一段段往块里装，装满 500 字就封块
        pieces, current = [], ""
        for para in body.split("\n\n"):
            para = para.strip()
            if not para:
                continue
            if len(current) + len(para) + 2 <= CHUNK_SIZE:
                current = f"{current}\n\n{para}" if current else para
            else:
                if current:
                    pieces.append(current)
                current = para
        if current:
            pieces.append(current)
        # 超长块硬切，相邻块重叠 CHUNK_OVERLAP 字防语义被切断
        for piece in pieces:
            if len(piece) <= CHUNK_SIZE:
                chunks.append({"text": piece, "source": source, "heading": heading})
            else:
                step = CHUNK_SIZE - CHUNK_OVERLAP
                for i in range(0, len(piece), step):
                    chunks.append(
                        {
                            "text": piece[i : i + CHUNK_SIZE],
                            "source": source,
                            "heading": heading,
                        }
                    )
    for i, c in enumerate(chunks):
        c["chunk_index"] = i
        # 内容哈希做 id：同一块重复 ingest 是 upsert 更新，不会重复入库
        c["id"] = hashlib.sha1(
            f"{source}|{i}|{c['text']}".encode("utf-8")
        ).hexdigest()
    return chunks


def get_collection(name: str = COLLECTION_NAME):
    import chromadb  # 延迟导入：没装 chromadb 时报错信息更清楚

    client = chromadb.PersistentClient(path=VECTOR_DB_DIR)
    return client.get_or_create_collection(
        name=name, metadata={"hnsw:space": "cosine"}
    )


def extract_pdf_text(path: str) -> str:
    """PDF 按页抽文本，页码当标题，检索结果能标出第几页。"""
    from pypdf import PdfReader

    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages, 1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(f"## 第{i}页\n\n{text}")
    return "\n\n".join(pages)


def ingest(collection_name: str = COLLECTION_NAME) -> dict:
    started = time.time()
    if not os.path.isdir(KNOWLEDGE_DIR):
        raise RuntimeError(f"知识库目录不存在：{KNOWLEDGE_DIR}")
    all_chunks = []
    files = []
    for name in sorted(os.listdir(KNOWLEDGE_DIR)):
        if not name.lower().endswith((".md", ".txt", ".pdf")):
            continue
        path = os.path.join(KNOWLEDGE_DIR, name)
        text = extract_pdf_text(path) if name.lower().endswith(".pdf") else open(path, encoding="utf-8").read()
        chunks = chunk_document(text, source=name)
        all_chunks.extend(chunks)
        files.append({"file": name, "chunks": len(chunks)})
    if not all_chunks:
        raise RuntimeError("knowledge/ 里没有 .md/.txt/.pdf 文档")
    vectors = embed_texts([c["text"] for c in all_chunks])
    collection = get_collection(collection_name)
    collection.upsert(
        ids=[c["id"] for c in all_chunks],
        embeddings=vectors,
        documents=[c["text"] for c in all_chunks],
        metadatas=[
            {
                "source": c["source"],
                "heading": c["heading"],
                "chunk_index": c["chunk_index"],
            }
            for c in all_chunks
        ],
    )
    summary = {
        "files": files,
        "total_chunks": len(all_chunks),
        "embedding_model": EMBEDDING_MODEL,
        "vector_dim": len(vectors[0]) if vectors else 0,
        "collection_count": collection.count(),
        "seconds": round(time.time() - started, 2),
    }
    clear_cache()  # 文档变了，旧检索结果作废
    log_event("ingest", summary)
    return summary


def ingest_file(path: str, source: str, collection_name: str = COLLECTION_NAME) -> dict:
    """单个上传文件入库：切块 -> 向量化 -> upsert 到该用户的 collection。"""
    text = extract_pdf_text(path) if path.lower().endswith(".pdf") else open(path, encoding="utf-8", errors="ignore").read()
    chunks = chunk_document(text, source=source)
    if not chunks:
        raise ValueError("文件里没有可入库的文本")
    vectors = embed_texts([c["text"] for c in chunks])
    collection = get_collection(collection_name)
    collection.upsert(
        ids=[c["id"] for c in chunks],
        embeddings=vectors,
        documents=[c["text"] for c in chunks],
        metadatas=[{"source": c["source"], "heading": c["heading"], "chunk_index": c["chunk_index"]} for c in chunks],
    )
    clear_cache()
    summary = {"file": source, "chunks": len(chunks), "collection_count": collection.count()}
    log_event("ingest_file", summary)
    return summary


def list_documents(collection_name: str = COLLECTION_NAME) -> list[dict]:
    """按 source 聚合出文档列表（文件名 + 块数）。"""
    collection = get_collection(collection_name)
    got = collection.get(include=["metadatas"])
    counts: dict[str, int] = {}
    for meta in got.get("metadatas") or []:
        source = (meta or {}).get("source", "未知")
        counts[source] = counts.get(source, 0) + 1
    return [{"file": f, "chunks": c} for f, c in sorted(counts.items())]


def delete_document(source: str, collection_name: str = COLLECTION_NAME) -> dict:
    """删文档：向量按 source 元数据整批删，清检索缓存。"""
    collection = get_collection(collection_name)
    before = collection.count()
    collection.delete(where={"source": source})
    clear_cache()
    summary = {"file": source, "deleted_chunks": before - collection.count(),
               "collection_count": collection.count()}
    log_event("delete_document", summary)
    return summary


def _tokenize(text: str) -> list[str]:
    """BM25 分词：英文按词，中文按字二元组（不引分词库的常用做法）。"""
    text = text.lower()
    tokens = re.findall(r"[a-z0-9]+", text)
    cjk = re.findall(r"[\u4e00-\u9fff]", text)
    tokens += ["".join(pair) for pair in zip(cjk, cjk[1:])]
    tokens += cjk
    return tokens


def _bm25_rank(query: str, corpus: list[dict], top_n: int) -> list[tuple[int, float]]:
    """BM25 关键词检索：词频饱和 + 文档长度归一 + 逆文档频率。"""
    docs_tokens = [_tokenize(c["text"]) for c in corpus]
    n = len(docs_tokens)
    if n == 0:
        return []
    avg_len = sum(len(d) for d in docs_tokens) / n or 1
    df: dict[str, int] = {}
    for tokens in docs_tokens:
        for tok in set(tokens):
            df[tok] = df.get(tok, 0) + 1
    query_tokens = _tokenize(query)
    scores = []
    for idx, tokens in enumerate(docs_tokens):
        tf: dict[str, int] = {}
        for tok in tokens:
            tf[tok] = tf.get(tok, 0) + 1
        score = 0.0
        for tok in query_tokens:
            if tok not in tf:
                continue
            idf = math.log(1 + (n - df[tok] + 0.5) / (df[tok] + 0.5))
            freq = tf[tok]
            score += idf * freq * 2.5 / (freq + 1.5 * (0.25 + 0.75 * len(tokens) / avg_len))
        if score > 0:
            scores.append((idx, score))
    scores.sort(key=lambda x: -x[1])
    return scores[:top_n]


def _rerank(query: str, candidates: list[dict], top_n: int) -> list[dict] | None:
    """bge-reranker 精排：问题和候选成对打分。失败返回 None 走融合顺序兜底。"""
    api_key = auth.user_key("siliconflow", "SILICONFLOW_API_KEY")
    if not api_key or os.environ.get("RAG_RERANK", "1") == "0":
        return None
    try:
        resp = requests.post(
            f"{EMBEDDING_BASE_URL}/rerank",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": RERANK_MODEL,
                "query": query,
                "documents": [c["text"] for c in candidates],
                "top_n": min(top_n, len(candidates)),
                "return_documents": False,
            },
            timeout=30,
        )
        resp.raise_for_status()
        ranked = []
        for item in resp.json()["results"]:
            hit = dict(candidates[item["index"]])
            hit["rerank_score"] = round(item["relevance_score"], 4)
            ranked.append(hit)
        return ranked
    except Exception as e:
        log_event("rerank_error", {"query": query, "error": str(e)[:200]})
        return None


def rewrite_query(query: str) -> str:
    """Query Rewrite：口语问题改写成检索友好的表达，失败回退原问题。

    例："那个请假要提前几天说来着" -> "年假申请需提前几天提交"
    用用户自己的模型 Key（BYOK），没 Key 或调用失败就用原问题，不阻断检索。
    """
    if os.environ.get("RAG_QUERY_REWRITE", "1") != "1":
        return query
    keys = auth.current_user_keys.get()
    api_key = keys.get("deepseek") or os.environ.get("DEEPSEEK_API_KEY", "")
    if not api_key:
        return query
    try:
        resp = requests.post(
            (keys.get("base_url") or "https://api.deepseek.com") + "/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": keys.get("model") or "deepseek-chat",
                "messages": [
                    {"role": "system", "content": "把用户问题改写成适合知识库检索的一句话：补全指代、去掉口语、保留关键实体。只输出改写结果。"},
                    {"role": "user", "content": query},
                ],
                "temperature": 0,
            },
            timeout=10,
        )
        rewritten = resp.json()["choices"][0]["message"]["content"].strip()
        return rewritten or query
    except Exception:
        return query


def search(query: str, k: int = 4, collection_name: str = COLLECTION_NAME) -> list[dict]:
    """入口：原问题 + 改写问题双路检索合并（multi-query），按块去重取高分。"""
    rewritten = rewrite_query(query)
    if rewritten == query:
        return _search_once(query, k, collection_name)
    merged: dict[str, dict] = {}
    for q in (query, rewritten):
        for hit in _search_once(q, k, collection_name):
            key = hit.get("text", "")[:80]  # _search_once 已删 id，按文本去重
            old = merged.get(key)
            if old is None or hit.get("score", 0) > old.get("score", 0):
                merged[key] = hit
    hits = sorted(merged.values(), key=lambda h: h.get("score", 0), reverse=True)[:k]
    log_event("search_rewrite", {"query": query, "rewritten": rewritten, "hits": len(hits)})
    return hits


def _search_once(query: str, k: int = 4, collection_name: str = COLLECTION_NAME) -> list[dict]:
    """混合检索：向量 + BM25 两路粗筛，RRF 融合，reranker 精排，阈值门控。"""
    started = time.time()
    cached = _cache_get(f'{collection_name}:{query}', k)
    if cached is not None:
        log_event("search", {"query": query, "k": k, "cache_hit": True,
                             "seconds": round(time.time() - started, 3)})
        return cached
    collection = get_collection(collection_name)
    if collection.count() == 0:
        return []
    # 全量语料（小知识库直接加载；大库时 BM25 应换专用索引）
    stored = collection.get(include=["documents", "metadatas"])
    corpus = [
        {
            "id": id_,
            "text": doc,
            "source": meta.get("source", ""),
            "heading": meta.get("heading", ""),
            "chunk_index": meta.get("chunk_index", -1),
        }
        for id_, doc, meta in zip(stored["ids"], stored["documents"], stored["metadatas"])
    ]
    by_id = {c["id"]: c for c in corpus}

    # 路一：向量检索
    query_vector = embed_texts([query])[0]
    result = collection.query(
        query_embeddings=[query_vector],
        n_results=min(CANDIDATE_K, collection.count()),
        include=["distances"],
    )
    vector_rank = []  # [(chunk_id, 相似度)]
    for id_, dist in zip(result["ids"][0], result["distances"][0]):
        vector_rank.append((id_, round(1 - dist, 4)))

    # 阈值门控：最高相似度都低于阈值，判定知识库没有相关内容
    top_vector_score = vector_rank[0][1] if vector_rank else 0.0
    if top_vector_score < SCORE_THRESHOLD:
        log_event(
            "search",
            {
                "query": query,
                "k": k,
                "gated": True,
                "top_vector_score": top_vector_score,
                "threshold": SCORE_THRESHOLD,
                "seconds": round(time.time() - started, 3),
            },
        )
        _cache_put(f'{collection_name}:{query}', k, [])
        return []

    # 路二：BM25 关键词检索
    bm25_rank = [(corpus[idx]["id"], round(score, 4)) for idx, score in _bm25_rank(query, corpus, CANDIDATE_K)]

    # RRF 融合：按排名倒数计分，两路都靠前的排最前
    fused: dict[str, float] = {}
    for rank, (id_, _score) in enumerate(vector_rank):
        fused[id_] = fused.get(id_, 0) + 1 / (60 + rank + 1)
    for rank, (id_, _score) in enumerate(bm25_rank):
        fused[id_] = fused.get(id_, 0) + 1 / (60 + rank + 1)
    vector_scores = dict(vector_rank)
    candidates = []
    for id_, rrf in sorted(fused.items(), key=lambda x: -x[1])[:CANDIDATE_K]:
        hit = dict(by_id[id_])
        hit["score"] = vector_scores.get(id_, 0.0)
        hit["rrf_score"] = round(rrf, 6)
        candidates.append(hit)

    # 精排：reranker 成对打分，失败用融合顺序
    ranked = _rerank(query, candidates, top_n=k)
    if ranked is not None:
        # 精排分过滤：相关块分数明显高于噪声块，低分块不喂给模型（至少留第一条）
        hits = [h for h in ranked if h.get("rerank_score", 0) >= RERANK_THRESHOLD] or ranked[:1]
    else:
        hits = candidates[:k]
    for h in hits:
        h.pop("id", None)
    log_event(
        "search",
        {
            "query": query,
            "k": k,
            "gated": False,
            "top_vector_score": top_vector_score,
            "reranked": ranked is not None,
            "hits": [
                {
                    "source": h["source"],
                    "heading": h["heading"],
                    "score": h["score"],
                    "rerank_score": h.get("rerank_score"),
                }
                for h in hits
            ],
            "seconds": round(time.time() - started, 3),
        },
    )
    _cache_put(f'{collection_name}:{query}', k, hits)
    return hits


def format_hits(hits: list[dict]) -> str:
    """拼成给模型看的文本：每段标来源，模型回答时照着标出处。"""
    if not hits:
        return "知识库里没有检索到相关内容。"
    lines = []
    for i, h in enumerate(hits, 1):
        where = h["source"] + (f"#{h['heading']}" if h["heading"] else "")
        lines.append(f"[{i}] 来源：{where}（相似度 {h['score']}）\n{h['text']}")
    return "\n\n".join(lines)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "stats"
    if cmd == "ingest":
        print(json.dumps(ingest(), ensure_ascii=False, indent=2))
    elif cmd == "search":
        q = sys.argv[2] if len(sys.argv) > 2 else "怎么请假"
        print(format_hits(search(q)))
    elif cmd == "stats":
        col = get_collection()
        print(f"collection={COLLECTION_NAME} chunks={col.count()} model={EMBEDDING_MODEL}")
    else:
        print("用法：python rag.py [ingest|search 问题|stats]")
