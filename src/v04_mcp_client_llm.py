"""
v4 · MCP Client，三大原语协同演示

这一版的看点不是"又调了个工具"，而是让你亲眼看到 Tools / Resources / Prompts
**三种原语各自不同的用法**，它们一起完成一次有温度的对话：

  ① Prompt（用户触发）   : 用户点了预置话术 comfort_me，我们 get_prompt 把它展开成对话开场。
  ② Resource（应用注入） : 我们的程序**主动**读取"成长日记"资源，塞进上下文当背景知识——
                          注意：不是 LLM 要求读的，是我们 Host 决定喂给它的。
  ③ Tool（模型自调）     : 把工具清单给 LLM，让它**自己**决定要不要查实时状态。

把三者的"控制权归属"对照着看，就彻底理解 MCP 协议为什么要分三种原语：
  Prompt 由用户控制、Resource 由应用控制、Tool 由模型控制。

跑法（两个终端）：
  终端 1:  python src/v04_mcp_server.py
  终端 2:  python src/v04_mcp_client_llm.py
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
SERVER_URL = "http://127.0.0.1:8000/mcp"

llm = OpenAI(api_key=os.environ.get("DEEPSEEK_API_KEY"), base_url=BASE_URL)


def mcp_tools_to_openai(mcp_tools) -> list:
    """MCP 工具 → function calling 格式（和 v3 一样，字段搬运）。"""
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


async def run(session: ClientSession, user_feeling: str) -> str:
    # 先把 Server 提供的三类清单都列出来，直观看到"现在有什么"
    tools = await session.list_tools()
    resources = await session.list_resources()
    prompts = await session.list_prompts()
    log.info(
        f"Server 提供：{len(tools.tools)} 个 Tool、"
        f"{len(resources.resources)} 个 Resource、{len(prompts.prompts)} 个 Prompt"
    )

    # 给对话一个稳定的人设
    messages = [
        {"role": "system", "content": "你是一个温柔的情感陪伴助手，陪伴养了电子宠物小黑的主人。"}
    ]

    # ① Prompt（用户触发）：取出预置话术，作为这轮对话的真正起点 ------------------
    log.info("① 取用 Prompt: comfort_me（模拟用户点了预置话术）")
    prompt = await session.get_prompt("comfort_me", {"user_feeling": user_feeling})
    for m in prompt.messages:
        messages.append({"role": m.role, "content": m.content.text})

    # ② Resource（应用注入）：我们主动读日记，当背景知识塞进去 --------------------
    #    划重点：这一步是**我们 Host 自己决定**要读、要塞的，LLM 全程没要求。
    log.info("② 读取 Resource: diary://xiaohei/recent（应用主动注入上下文）")
    diary = await session.read_resource("diary://xiaohei/recent")
    diary_text = diary.contents[0].text
    messages.insert(1, {"role": "system", "content": "【小黑的成长日记】\n" + diary_text})

    # ③ Tool（模型自调）：把工具交给 LLM，让它自己决定调不调 --------------------
    openai_tools = mcp_tools_to_openai(tools)
    log.info("③ 进入 LLM 循环，工具是否被调用由模型自己决定")
    while True:
        resp = llm.chat.completions.create(model=MODEL, messages=messages, tools=openai_tools)
        msg = resp.choices[0].message
        if not msg.tool_calls:
            return msg.content  # LLM 不再要工具 → 这是最终回复
        messages.append(msg)
        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments)
            log.info(f"   模型决定调用 Tool: {tc.function.name}({args})")
            result = await session.call_tool(tc.function.name, args)
            messages.append(
                {"role": "tool", "tool_call_id": tc.id, "content": result.content[0].text}
            )


async def main():
    if not os.environ.get("DEEPSEEK_API_KEY"):
        raise SystemExit("缺少 DEEPSEEK_API_KEY。请把 .env.example 复制为 .env 并填入你的 key。")

    user_feeling = "今天加班到很晚，特别想小黑"
    try:
        async with streamablehttp_client(SERVER_URL) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                log.info(f"已连接到独立运行的 MCP Server（{SERVER_URL}）")
                print(f"\n👤 用户触发了「安慰一下我」(comfort_me)，心情：{user_feeling}\n")
                reply = await run(session, user_feeling)
                print(f"\n🤖 助手：{reply}\n")
    except Exception as e:
        raise SystemExit(
            f"连接 Server 失败：{e}\n请先在另一个终端运行：python src/v04_mcp_server.py"
        )

    print("=" * 60)
    print("思考题（带着这些进 v5）：")
    print("1. 同样是'给 LLM 喂信息'，为什么日记要做成 Resource，而查状态要做成 Tool？")
    print("   把日记也写成一个 read_diary 工具，会有什么坏处？")
    print("2. comfort_me 这套话术放在 Server 里，意味着别的 Host 也能直接复用它。")
    print("   如果写死在本 client 代码里，会损失什么？")
    print("3. 我们一直用自己写的 client。把这个 Server 配进 Claude Desktop / Claude Code")
    print("   这种现成 Host，它能自动发现并使用这三种原语吗？（v5 验证）")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
