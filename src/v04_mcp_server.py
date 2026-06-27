"""
v4 · MCP Server（补齐三大原语：Tools + Resources + Prompts）

v3 我们只用了 Tools。但 MCP 协议其实定义了**三种**给 LLM 提供能力的原语，区别在于
"由谁来决定使用它"——这是理解 MCP 协议的核心，记死这张表：

  ┌────────────┬──────────────────────┬─────────────────────────────┐
  │ 原语        │ 由谁控制              │ 类比                         │
  ├────────────┼──────────────────────┼─────────────────────────────┤
  │ Tools      │ 模型(LLM)决定调用     │ 函数 / 动作（会改变世界、要执行）│
  │ Resources  │ 应用(Host)决定注入    │ 只读文件 / 上下文资料（@某文件）│
  │ Prompts    │ 用户决定触发          │ 斜杠命令 / 预置话术模板         │
  └────────────┴──────────────────────┴─────────────────────────────┘

这一版我们把三种都挂到 Server 上，下一步（client）会演示它们各自不同的用法。

跑法不变（两个终端）：
  终端 1:  python src/v04_mcp_server.py
  终端 2:  python src/v04_mcp_client_llm.py

观察重点：
  1. Server 现在同时对外提供 list_tools / list_resources / list_prompts 三类清单。
  2. 注意三个装饰器：@mcp.tool / @mcp.resource / @mcp.prompt，写法像，但语义完全不同。
  3. 看终端 1 日志，你会看到它们被"触发的时机和方式"不一样（详见 client 注释）。
"""

import logging

from mcp.server.fastmcp import FastMCP

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [SERVER] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("xiaohei-server")

mcp = FastMCP("xiaohei-companion")


# ── 原语一：Tool（模型主动调用的"动作"）─────────────────────────────
# LLM 看了它的描述，自己决定要不要调。和 v2/v3 完全一样。
@mcp.tool()
def get_xiaohei_status(detail: str = "all") -> dict:
    """查询电子宠物小黑此刻的实时状态（心情、饥饿度、距上次陪玩时间）。"""
    log.info(f"🔧 [Tool] get_xiaohei_status(detail={detail!r}) —— 模型决定调用")
    full = {"name": "小黑", "mood": "有点想你", "hunger": 72, "last_played_hours": 6}
    return {"name": full["name"], "mood": full["mood"]} if detail == "mood" else full


# ── 原语二：Resource（应用注入的"只读上下文资料"）────────────────────
# 注意它和 Tool 的本质区别：日记是**一份资料**，不是一个"动作"。它不"执行"什么，
# 只是被读取、当作背景知识塞进上下文。用 URI 来标识，像文件路径一样。
# 谁来读它、何时读，是**应用(Host)**决定的，不是 LLM 主动调的。
@mcp.resource("diary://xiaohei/recent")
def xiaohei_diary() -> str:
    """小黑最近几天的成长日记（只读资料）。"""
    log.info("📖 [Resource] diary://xiaohei/recent —— 被应用读取")
    return (
        "6/24 学会了用爪子扒开零食罐，得意了一整天。\n"
        "6/25 主人加班没回家，它趴在门口等到睡着。\n"
        "6/26 下雨，对着窗户发了好久呆，有点蔫。\n"
        "6/27 早上很精神，但到现在没人陪玩，开始想主人了。"
    )


# ── 原语三：Prompt（用户触发的"预置模板"）──────────────────────────
# 它是一段"可被一键取用的对话开场/话术模板"，参数由用户填。
# 谁来触发它，是**用户**——好比在客户端点了一个斜杠命令 /comfort_me。
# 把它放在 Server（而非写死在 client 代码里），任何 Host 都能复用这套话术。
@mcp.prompt()
def comfort_me(user_feeling: str = "有点想小黑") -> str:
    """一键生成'安慰想念小黑的主人'的对话开场。"""
    log.info(f"📝 [Prompt] comfort_me(user_feeling={user_feeling!r}) —— 被用户取用")
    return (
        f"我现在{user_feeling}。请你用温柔的口吻安慰我，"
        "并结合小黑此刻的真实状态、以及它最近的成长日记，让我安心一点。"
    )


if __name__ == "__main__":
    log.info("MCP Server(v4) 启动，监听 http://127.0.0.1:8000/mcp （Ctrl+C 退出）")
    mcp.run(transport="streamable-http")
