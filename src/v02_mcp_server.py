"""
v2 · 把工具拆成独立 MCP Server（先不接 LLM）

这一版用 MCP 官方 Python SDK（FastMCP）把 v1 里的 get_xiaohei_status 搬进一个
**独立进程的 MCP Server**。和 v1 最大的区别：

  v1：schema(手写) + 实现 + 分发表，三件套焊死在一个文件、一个进程里。
  v2：你只写"实现"，schema 由 FastMCP 从函数签名 + docstring **自动生成**；
      工具活在独立进程里，靠 MCP 协议(JSON-RPC over stdio)对外提供，谁都能来发现、调用。

这个文件**本身不会主动干活**——它是个 Server，等着别人(Client)通过 stdio 连进来。
要看它工作，运行隔壁的探针：`python src/v02_probe.py`（那个脚本会把本文件当子进程拉起）。

观察重点：
  1. 你没有再手写任何 JSON schema——@mcp.tool() 自动从下面函数的签名和 docstring 生成。
     回想 v1 的思考题2"能不能让实现自己把说明书带出来"，答案就是这个。
  2. 工具的"实现"和"调用方"现在被一道进程边界彻底隔开了，这就是"解耦"。
  3. 但这里**一行 LLM 代码都没有**。Server 只会说 MCP，不会说 function calling。
     v3 才会把它和 LLM 接起来。
"""

from mcp.server.fastmcp import FastMCP

# 给这个 Server 起个名字。Client 连上来 initialize 时会看到它。
mcp = FastMCP("xiaohei-companion")


@mcp.tool()
def get_xiaohei_status(detail: str = "all") -> dict:
    """查询电子宠物小黑此刻的状态，包括心情、饥饿度、距上次陪玩的时间。

    Args:
        detail: all=返回全部状态；mood=只返回心情。
    """
    # 注意：这段函数体和 v1 几乎一字不差——真正搬家的只是"它住在哪/怎么被找到"。
    # schema 不用手写了，FastMCP 会读上面的类型注解(detail: str)和 docstring 自动生成。
    full = {
        "name": "小黑",
        "mood": "有点想你",
        "hunger": 72,
        "last_played_hours": 6,
    }
    if detail == "mood":
        return {"name": full["name"], "mood": full["mood"]}
    return full


if __name__ == "__main__":
    # 默认用 stdio 传输：Server 通过标准输入/输出收发 JSON-RPC 消息。
    # 这也是 Claude Desktop / Claude Code 拉起本地 MCP Server 的标准方式。
    mcp.run()
