"""
v3 · MCP Client + LLM（HTTP 版，连接已经常驻的 Server）

这是 v3 重构后的 Client。和上一版的区别：它**不再自己拉起 Server**，而是连接一个
已经在另一个终端独立运行的 Server（v03_mcp_server.py）。Client 只负责一件事——
当那个"双语翻译官"：左手用 MCP 协议连 Server，右手用 function calling 连 DeepSeek。

跑法（开两个终端，先起 Server 再起本文件）：
  终端 1:  python src/v03_mcp_server.py        # 先跑，挂住别关
  终端 2:  python src/v03_mcp_client_llm.py     # 再跑这个

完整链路（对照笔记开头那张三角色图）：
  ① Client 连上常驻 Server，list_tools 拿到 MCP 工具
  ② 【翻译】MCP 工具格式 ──→ DeepSeek 的 tools 格式
  ③ Client 把 messages + tools 发给 LLM
  ④ LLM 返回 tool_calls（要调哪个工具、参数）
  ⑤ 【翻译回去】Client 用 MCP 的 call_tool 请求 Server 执行
  ⑥ 把结果回填 messages，再请求一次
  ⑦ LLM 给出自然语言回复

观察重点：
  1. 一边看本终端的 [CLIENT] 日志，一边看终端 1 的 [SERVER] 日志——你会看到第④步
     LLM 决定调用后，请求"飞"到了终端 1 被执行。两个进程真正分家了。
  2. mcp_tools_to_openai() 这个翻译函数有多简单——因为 MCP 的 inputSchema 和 OpenAI 的
     parameters 本来就是同一种 JSON Schema。这就是"MCP 建在 function calling 之上"的证据。
  3. LLM 和 Server 从不直接说话，全靠 Client 居中转述。
"""

import asyncio
import json
import logging
import os

from dotenv import load_dotenv
from openai import OpenAI

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [CLIENT] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("xiaohei-client")

BASE_URL = "https://api.deepseek.com"
MODEL = "deepseek-chat"
SERVER_URL = "http://127.0.0.1:8000/mcp"  # 对应 v03_mcp_server.py 监听的地址

llm = OpenAI(api_key=os.environ.get("DEEPSEEK_API_KEY"), base_url=BASE_URL)


def mcp_tools_to_openai(mcp_tools) -> list:
    """★ 翻译官的核心 ★ 把 MCP 的工具描述转成 DeepSeek 能懂的 tools 格式。

    几乎是字段改名 + 直接搬运：
        MCP 的 t.name        → function.name
        MCP 的 t.description  → function.description
        MCP 的 t.inputSchema  → function.parameters   （两边本来就都是 JSON Schema）
    """
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.inputSchema,
            },
        }
        for t in mcp_tools.tools
    ]


async def chat_once(session: ClientSession, user_input: str) -> str:
    # ①+② 发现工具并翻译
    mcp_tools = await session.list_tools()
    openai_tools = mcp_tools_to_openai(mcp_tools)
    log.info(f"从 Server 发现 {len(openai_tools)} 个工具，已翻译成 function calling 格式")

    messages = [
        {
            "role": "system",
            "content": "你是一个温柔的情感陪伴助手。用户养了一只叫小黑的电子宠物。"
            "回答关于小黑的问题前，必须先用工具查它的真实状态，再用温暖的口吻转达。",
        },
        {"role": "user", "content": user_input},
    ]

    # ③ 发给 LLM
    log.info("→ 第一次请求 LLM（带上工具清单）")
    first = llm.chat.completions.create(model=MODEL, messages=messages, tools=openai_tools)
    choice = first.choices[0]
    log.info(f"← LLM 返回 finish_reason = {choice.finish_reason}")

    if not choice.message.tool_calls:
        return choice.message.content

    messages.append(choice.message)

    # ④+⑤ LLM 点名调工具 → Client 通过 MCP 请求常驻 Server 执行
    for tc in choice.message.tool_calls:
        fn_name = tc.function.name
        fn_args = json.loads(tc.function.arguments)
        log.info(f"LLM 决定调用 {fn_name}({fn_args}) → 通过 MCP 发往 Server（看终端1日志）")
        mcp_result = await session.call_tool(fn_name, fn_args)
        result_text = mcp_result.content[0].text
        log.info(f"← Server 返回 {result_text}")
        messages.append(
            {"role": "tool", "tool_call_id": tc.id, "content": result_text}
        )

    # ⑥+⑦ 回填后再请求一次，拿自然语言回复
    log.info("→ 第二次请求 LLM（这次带上了工具结果）")
    second = llm.chat.completions.create(model=MODEL, messages=messages, tools=openai_tools)
    return second.choices[0].message.content


async def main():
    if not os.environ.get("DEEPSEEK_API_KEY"):
        raise SystemExit("缺少 DEEPSEEK_API_KEY。请把 .env.example 复制为 .env 并填入你的 key。")

    user_input = "小黑最近怎么样呀？我有点想它了。"
    try:
        async with streamablehttp_client(SERVER_URL) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                log.info(f"已连接到独立运行的 MCP Server（{SERVER_URL}）")
                print(f"\n👤 用户：{user_input}\n")
                reply = await chat_once(session, user_input)
                print(f"\n🤖 助手：{reply}\n")
    except Exception as e:
        raise SystemExit(
            f"连接 Server 失败：{e}\n"
            "请先在另一个终端运行：python src/v03_mcp_server.py"
        )

    print("=" * 60)
    print("思考题（带着这些进 v4）：")
    print("1. 整条链路里 LLM 和 Server 直接说过话吗？还是全靠 Client 居中转述？")
    print("2. 我们目前只用到了 MCP 三原语里的 Tools（可被调用的动作）。")
    print("   想给 LLM 提供'小黑的成长日记'这种**只读上下文**，用 Tool 合适吗？")
    print("   MCP 还准备了 Resources 和 Prompts，它们各自该装什么？")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
