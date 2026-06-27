"""
v2 · 最简探针 Client（不接 LLM，纯手动验证 MCP Server 能用）

这个脚本扮演一个最朴素的 MCP Client：把 v02_mcp_server.py 当子进程拉起来，
通过 stdio 和它握手，然后做 MCP 里最核心的两个动作：
    - list_tools()  : 问 Server"你有哪些工具？"——看它把自动生成的 schema 还回来
    - call_tool()   : 跨进程真正调一次工具，拿回结果

观察重点：
  1. list_tools 返回的 inputSchema 是 Server 那边 @mcp.tool() **自动生成**的，
     你在整个 v2 里没手写过一行 schema。对比 v1 那段几十行的 TOOLS_SCHEMA。
  2. call_tool 的结果是跨进程拿回来的——工具真的活在另一个进程里。
  3. 整个过程没有 LLM 参与。这一版我们是"人肉"扮演了 LLM 的角色（手动决定调哪个工具、
     手动填参数）。v3 就是把这个"人肉决策"换成真正的 LLM。
"""

import asyncio

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# 告诉 Client：用 python 把这个 server 文件当子进程启动，通过它的 stdio 通信
SERVER = StdioServerParameters(command="python", args=["src/v02_mcp_server.py"])


async def main():
    async with stdio_client(SERVER) as (read, write):
        async with ClientSession(read, write) as session:
            # 握手：交换协议版本、能力。之后才能 list/call。
            await session.initialize()
            print("✅ 已连接 MCP Server，握手完成\n")

            # ── 动作一：发现工具 ──────────────────────────────
            tools = await session.list_tools()
            print("📋 Server 自报的工具列表（schema 是 Server 自动生成的）：")
            for t in tools.tools:
                print(f"  - {t.name}: {t.description}")
                print(f"    inputSchema: {t.inputSchema}")
            print()

            # ── 动作二：跨进程调用工具 ────────────────────────
            # 这里的工具名和参数是我们"人肉"指定的——v3 会换成 LLM 来决定。
            print("🔧 手动调用 get_xiaohei_status(detail='all') ...")
            result = await session.call_tool("get_xiaohei_status", {"detail": "all"})
            # MCP 的返回是一组 content 块，文本结果在 .content[0].text 里
            print(f"   返回内容: {result.content[0].text}\n")

    # ── 思考题（带着这些进 v3）────────────────────────────
    print("=" * 60)
    print("思考题：")
    print("1. 现在'调哪个工具、参数填啥'是我们人肉决定的。要让 LLM 来决定，")
    print("   得把 list_tools 拿到的东西喂给它——但 LLM 只认 function calling 的")
    print("   tools 格式，不认 MCP 的格式。中间缺的那层'翻译'，谁来做？")
    print("2. Server 和 LLM 现在是两个互不相识的世界。把它们接起来的'翻译官'，")
    print("   应该住在三角色里的哪一个角色里？（回看笔记开头那张图）")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
