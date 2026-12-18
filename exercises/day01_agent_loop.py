"""
Day 1 · Agent Loop + Tool Calling（Python 主线版）

不用任何 API Key，先把 Agent 的骨架跑通：
    messages（状态） -> model 决策 -> tool call（action）
    -> 工具执行（副作用） -> tool result 回写状态 -> 再次决策

运行：python3 day01_agent_loop.py

跑通后做 3 个小挑战（每题 10 分钟左右）：
1. 把 calculator 改成会抛错的输入（如 "1/0"），确认 loop 不会无限循环，
   而是把错误作为 tool result 回写给 model。
2. 把 max_steps 改成 1，观察 loop 如何被步数上限截停。
3. 新增一个工具 get_time()，并在 FakeModel 的脚本里调用它。
   体会：加工具 = 加一个函数 + 在 TOOLS 里注册，不用改 loop 本身。
"""

from __future__ import annotations

import ast
import operator
from typing import Any, Callable

# ---------- 1. 工具：纯函数，输入输出都可序列化 ----------
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub,
        ast.Mult: operator.mul, ast.Div: operator.truediv}


def calculator(expression: str) -> float:
    """安全地计算四则运算（不用 eval）。"""
    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
        raise ValueError(f"不支持的表达式: {expression!r}")
    return _eval(ast.parse(expression, mode="eval"))


def get_weather(city: str) -> dict[str, Any]:
    """模拟天气工具，真实项目里这里换成 HTTP 请求。"""
    fake = {"上海": {"temp_c": 8, "condition": "晴"},
            "北京": {"temp_c": 2, "condition": "多云"}}
    if city not in fake:
        raise ValueError(f"没有 {city} 的天气数据")
    return {"city": city, **fake[city]}


TOOLS: dict[str, Callable[..., Any]] = {
    "calculator": calculator,
    "get_weather": get_weather,
}

# ---------- 2. 模型：先用脚本假装 LLM，之后换成真实 API ----------
class FakeModel:
    """按脚本依次返回决策。真实 LLM 返回的是同样的结构，
    只是决策来自模型推理，而不是写死的列表。"""

    def __init__(self) -> None:
        self.script = [
            {"type": "tool_call", "tool_name": "get_weather",
             "args": {"city": "上海"}},
            {"type": "tool_call", "tool_name": "calculator",
             "args": {"expression": "8 * 9 + 5"}},
            {"type": "final",
             "text": "上海今天晴，8°C；顺便算了 8*9+5 = 77。"},
        ]

    def __call__(self, messages: list[dict], tools: dict) -> dict:
        return self.script.pop(0)


# ---------- 3. Agent Loop：这就是所有框架底下都在做的事 ----------
def run_agent(user_input: str, max_steps: int = 5) -> str:
    model = FakeModel()
    messages: list[dict] = [{"role": "user", "content": user_input}]

    for step in range(1, max_steps + 1):
        decision = model(messages=messages, tools=TOOLS)
        print(f"[step {step}] decision = {decision}")

        if decision["type"] == "final":
            return decision["text"]

        # 工具执行：报错也不能让 loop 崩掉，要回写成 tool result
        try:
            result = TOOLS[decision["tool_name"]](**decision["args"])
        except Exception as exc:  # noqa: BLE001 - 教学演示，故意兜底
            result = {"error": str(exc)}

        print(f"[step {step}] tool result = {result}")
        messages.append({"role": "tool", "content": str(result)})

    return f"达到 max_steps={max_steps}，强制停止，避免无限循环。"


if __name__ == "__main__":
    answer = run_agent("上海今天天气怎么样？另外帮我算 8*9+5")
    print("\n最终回答:", answer)
