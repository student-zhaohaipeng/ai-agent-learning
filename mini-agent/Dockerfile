FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY *.py index.html ./
COPY knowledge/ knowledge/

# 向量库、日志、报告输出挂 volume 持久化，容器重建不丢
VOLUME ["/app/vector_db", "/app/logs", "/app/outputs"]

EXPOSE 8001
HEALTHCHECK --interval=30s --timeout=5s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8001/health')"

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8001"]
