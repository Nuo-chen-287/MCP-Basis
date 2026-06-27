"""
v5 · 同一个 Server，挂进真实 Host（我们这次一行 client 代码都不写）

和 v4 的 Server 比，业务内容**完全一样**（同样三个原语：Tool / Resource / Prompt）。
唯一的改动是最后一行——传输从 streamable-http 换回 **stdio**：

  为什么用 stdio？因为这一版要让一个现成 Host（Claude Code / Claude Desktop）**自己来
  拉起并管理**这个 Server。Host 读配置文件 → 按 command 把本文件当子进程启动 → 通过
  stdio 跟它说 MCP。这正是"本地、由 Host 托管生命周期"的经典场景（回看 v3 的传输决策表）。

重点体会：从这里开始，**我们没有写任何 client / 翻译 / LLM 循环代码**。那些活全部由
Claude Code 这个 Host 替我们做了——它发现工具、翻译成 function calling、调用、回填……
我们做的只是"声明一个 server + 在配置里登记它"。这就是 MCP 标准的红利。

怎么用（见 .mcp.json，以及笔记 V5 的步骤）：
  - 不需要你手动 `python` 跑它。Host 会自己启动它。
  - 在一个新的 Claude Code 会话里批准这个 server 后，直接问"小黑怎么样了"，
    你会看到 Host 自动调用了我们的工具。

注意：stdio 传输下 stdout 是协议通道，严禁 print；下面用 logging 打到 stderr 是安全的。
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


# 原语一：Tool —— 模型主动调用的"动作"
@mcp.tool()
def get_xiaohei_status(detail: str = "all") -> dict:
    """查询电子宠物小黑此刻的实时状态（心情、饥饿度、距上次陪玩时间）。"""
    log.info(f"🔧 [Tool] get_xiaohei_status(detail={detail!r})")
    full = {"name": "小黑", "mood": "有点想你", "hunger": 72, "last_played_hours": 6}
    return {"name": full["name"], "mood": full["mood"]} if detail == "mood" else full


# 原语二：Resource —— 应用注入的"只读资料"
@mcp.resource("diary://xiaohei/recent")
def xiaohei_diary() -> str:
    """小黑最近几天的成长日记（只读资料）。"""
    log.info("📖 [Resource] diary://xiaohei/recent")
    return (
        "6/24 学会用爪子扒开零食罐，得意了一整天。\n"
        "6/25 主人加班没回家，它趴在门口等到睡着。\n"
        "6/26 下雨，对着窗户发了好久呆，有点蔫。\n"
        "6/27 早上很精神，但到现在没人陪玩，开始想主人了。"
    )


# 原语三：Prompt —— 用户触发的"预置话术"
@mcp.prompt()
def comfort_me(user_feeling: str = "有点想小黑") -> str:
    """一键生成'安慰想念小黑的主人'的对话开场。"""
    log.info(f"📝 [Prompt] comfort_me(user_feeling={user_feeling!r})")
    return (
        f"我现在{user_feeling}。请你用温柔的口吻安慰我，"
        "并结合小黑此刻的真实状态、以及它最近的成长日记，让我安心一点。"
    )


if __name__ == "__main__":
    # 唯一的改动：用默认的 stdio 传输，好让 Host 自己把我们当子进程拉起
    mcp.run()
