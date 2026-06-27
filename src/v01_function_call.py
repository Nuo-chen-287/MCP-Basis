"""
v1 · 裸 Function Call（完全不碰 MCP）

这一版用 DeepSeek 手写一遍完整的 function calling 循环，目的是建立"工具调用最底层
到底发生了什么"的基线。注意：这里**没有任何 MCP**，工具的 schema、实现、分发逻辑
全部焊死在这一个文件里——这正是后面 MCP 要拆解的痛点。

场景：情感陪伴助手 + 一只叫"小黑"的电子宠物。用户关心小黑的近况，助手需要先
"查一下小黑的状态"才能回答。

观察重点（跑起来重点看这几样）：
  1. 第一次请求 LLM，它返回的不是文字，而是 finish_reason="tool_calls"——它在说
     "我要调工具，但我自己调不了，你帮我调"。
  2. 工具是**我们本地的 Python 函数**在跑，LLM 全程没碰到真正的数据。
  3. 我们把执行结果以 role="tool" 塞回 messages，再请求**第二次**，LLM 才给自然语言回复。
  4. 数一数：tools 的 JSON schema、get_xiaohei_status 的实现、name->函数 的分发表，
     三样东西全挤在这个文件里。想象一下要给另一个程序复用这个工具有多难。
"""

import json
import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# 模型 / 端点常量集中放这里，方便换 Qwen 时只改这一处
BASE_URL = "https://api.deepseek.com"
MODEL = "deepseek-chat"

client = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url=BASE_URL,
)


# ── 第一块：工具的"实现" ───────────────────────────────────────────
# 这是真正干活的本地函数。LLM 永远不会执行它，只会"请求"我们执行它。
def get_xiaohei_status(detail: str = "all") -> dict:
    """模拟一个数据源：返回小黑此刻的状态。真实项目里这里会查数据库 / 调 API。"""
    full = {
        "name": "小黑",
        "mood": "有点想你",        # 心情
        "hunger": 72,             # 饥饿度 0-100，越高越饿
        "last_played_hours": 6,   # 距离上次陪它玩过去了几小时
    }
    if detail == "mood":
        return {"name": full["name"], "mood": full["mood"]}
    return full


# ── 第二块：工具的"描述（schema）" ─────────────────────────────────
# 这段 JSON 是给 LLM 看的"说明书"：工具叫什么、干什么、要什么参数。
# LLM 完全靠这段文字来决定"要不要调、怎么填参数"。注意它和上面的实现是
# 两份独立的东西，靠下面的分发表(TOOL_REGISTRY)用名字硬连起来。
TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "get_xiaohei_status",
            "description": "查询电子宠物小黑此刻的状态，包括心情、饥饿度、距上次陪玩的时间。",
            "parameters": {
                "type": "object",
                "properties": {
                    "detail": {
                        "type": "string",
                        "enum": ["all", "mood"],
                        "description": "all=返回全部状态；mood=只返回心情",
                    }
                },
                "required": [],
            },
        },
    }
]

# ── 第三块：分发表，把"名字"映射回"实现" ───────────────────────────
# LLM 只会还给我们一个字符串名字 "get_xiaohei_status"，得靠这张表找回函数。
TOOL_REGISTRY = {
    "get_xiaohei_status": get_xiaohei_status,
}


def chat_once(user_input: str) -> str:
    """走一遍完整的 function calling 流程，返回助手最终的自然语言回复。"""
    messages = [
        {
            "role": "system",
            "content": "你是一个温柔的情感陪伴助手。用户养了一只叫小黑的电子宠物。"
            "回答关于小黑的问题前，必须先用工具查它的真实状态，再用温暖的口吻转达。",
        },
        {"role": "user", "content": user_input},
    ]

    # —— 第一次请求：把工具说明书一起发过去，看 LLM 决定要不要调 ——
    first = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=TOOLS_SCHEMA,   # 关键：把 schema 交给 LLM
    )
    choice = first.choices[0]
    print(f"[debug] 第一次 finish_reason = {choice.finish_reason}")

    # 如果模型没要求调工具，直接就是答案（比如用户只是闲聊）
    if not choice.message.tool_calls:
        return choice.message.content

    # —— 模型要求调工具：把它这条带 tool_calls 的消息原样记进历史 ——
    messages.append(choice.message)

    # —— 逐个执行模型点名的工具，结果以 role="tool" 回填 ——
    for tool_call in choice.message.tool_calls:
        fn_name = tool_call.function.name
        fn_args = json.loads(tool_call.function.arguments)  # 模型填的参数是 JSON 字符串
        print(f"[debug] 模型要求调用: {fn_name}({fn_args})")

        result = TOOL_REGISTRY[fn_name](**fn_args)          # 真正在本地执行
        print(f"[debug] 本地执行结果: {result}")

        messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call.id,  # 必须带上，告诉模型这是哪次调用的结果
                "content": json.dumps(result, ensure_ascii=False),
            }
        )

    # —— 第二次请求：模型这次拿到了真实数据，给出自然语言回复 ——
    second = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=TOOLS_SCHEMA,
    )
    return second.choices[0].message.content


def main():
    if not os.environ.get("DEEPSEEK_API_KEY"):
        raise SystemExit("缺少 DEEPSEEK_API_KEY。请把 .env.example 复制为 .env 并填入你的 key。")

    user_input = "小黑最近怎么样呀？我有点想它了。"
    print(f"\n👤 用户：{user_input}\n")
    reply = chat_once(user_input)
    print(f"\n🤖 助手：{reply}\n")

    # ── 思考题（带着这些进 v2）──────────────────────────────────────
    print("=" * 60)
    print("思考题：")
    print("1. 如果另一个程序（甚至别的团队）也想用 get_xiaohei_status，")
    print("   它得拷走哪几样东西？少拷一样会怎样？")
    print("2. 工具的'说明书(schema)'和'实现'现在是两份分开的东西，靠名字硬连。")
    print("   工具变多以后，这两份会怎样越来越难维护？")
    print("3. 整个 function calling 循环里，LLM 真的'碰到'小黑的数据了吗？")
    print("   还是它只是在指挥我们的代码去碰？")
    print("=" * 60)


if __name__ == "__main__":
    main()
