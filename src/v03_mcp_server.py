"""
v3 · MCP Server（HTTP 版，独立进程常驻）

这是 v3 重构后的 Server。和 v2 的区别只有一处——**传输方式从 stdio 换成了 streamable-http**：

  v2 (stdio)：Client 把 Server 当子进程拉起，靠标准输入输出通信。
              天生是一个进程树、一个终端，没法"两个终端各管一边"。
  v3 (http) ：Server 变成一个常驻的 HTTP 服务，自己跑在一个终端里、监听端口；
              Client 在另一个终端通过 URL 连进来。Server 不知道 Client 何时来、来几个。

工具本身（get_xiaohei_status）和 v2 一模一样，没动。换的只是"它怎么被连上"。

跑法（开两个终端）：
  终端 1（本文件，常驻）:  python src/v03_mcp_server.py
  终端 2（隔壁的 Client）:  python src/v03_mcp_client_llm.py

观察重点：
  1. 启动后这个终端会**挂住不退**——它在监听 http://127.0.0.1:8000/mcp 等人来连。
  2. 每当 Client 调一次工具，这个终端就会打印一行 [SERVER] 日志。你能亲眼看到
     "请求从另一个进程飞过来、在这里被执行"。这就是 Client/Server 真正分家的样子。
"""

import logging

from mcp.server.fastmcp import FastMCP

# 给 Server 配一套带时间戳的日志，方便在终端 1 看到每一次调用何时到达
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [SERVER] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("xiaohei-server")

# 默认监听 127.0.0.1:8000，HTTP 路径 /mcp
mcp = FastMCP("xiaohei-companion")


@mcp.tool()
def get_xiaohei_status(detail: str = "all") -> dict:
    """查询电子宠物小黑此刻的状态，包括心情、饥饿度、距上次陪玩的时间。

    Args:
        detail: all=返回全部状态；mood=只返回心情。
    """
    # stdio 传输下严禁往 stdout 打印（会污染协议）；换成 HTTP 后就可以放心打日志了。
    log.info(f"📥 收到调用 get_xiaohei_status(detail={detail!r})")
    full = {"name": "小黑", "mood": "有点想你", "hunger": 72, "last_played_hours": 6}
    result = {"name": full["name"], "mood": full["mood"]} if detail == "mood" else full
    log.info(f"📤 返回 {result}")
    return result


if __name__ == "__main__":
    log.info("MCP Server 启动，监听 http://127.0.0.1:8000/mcp （Ctrl+C 退出）")
    # 关键：transport 选 streamable-http，Server 才会作为常驻 HTTP 服务运行
    mcp.run(transport="streamable-http")
