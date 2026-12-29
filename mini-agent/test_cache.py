"""验证检索缓存：同一问题连查两次，第二次应命中缓存、耗时毫秒级。"""

import time

import rag

for i in (1, 2):
    started = time.time()
    hits = rag.search("入职满5年有几天年假")
    print(f"第{i}次: {hits[0]['source']} 耗时 {time.time() - started:.3f}s")
