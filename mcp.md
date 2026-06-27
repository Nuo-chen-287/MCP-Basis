# MCP 学习笔记（痛点驱动 · 渐进迭代）

> 场景贯穿全篇：**情感陪伴助手 + 一只叫"小黑"的电子宠物**。
> 学习方式：每一版都是能直接 `python src/vXX_*.py` 跑起来的代码，亲手跑、亲眼看差异。

## 一个先记住的全局结构

MCP 把世界分成三个角色，别搞混：

```
┌────────────────────────────────────────────────────────────┐
│  Host（你的程序 / Claude Desktop / Claude Code）             │
│   ├── 内置一个 MCP Client（负责说 MCP 协议）                 │
│   └── 内置和 LLM 对话的逻辑（负责说 function calling）       │
└──────────────┬───────────────────────────┬─────────────────┘
               │ MCP 协议(JSON-RPC)         │ HTTP / function calling
               ▼                            ▼
        ┌─────────────┐              ┌─────────────┐
        │ MCP Server  │              │     LLM     │
        │ (工具/数据)  │              │ (DeepSeek)  │
        └─────────────┘              └─────────────┘
```

**关键纠正**（开篇就要纠正的常见误解）：MCP Server **不会**直接和用户提示词一起塞给 LLM。
是 **Client 居中当翻译**——它先从 Server 发现工具，把工具描述翻译成 LLM 能懂的格式；
LLM 决定调用后，又是 Client 拿着 LLM 的指令去调 Server。**LLM 自始至终不知道 MCP 存在，
它只会说 function calling。** 这条主线我们会从 v1 一路验证到 v5。

---

## V1：裸 Function Call（完全不碰 MCP）

要理解 MCP 多做了什么，得先看清它脚下的地基——**Function Calling**。所以 v1 故意一点 MCP
都不用，纯手写一遍 LLM 调工具的完整循环。等你亲手感受到"工具全焊死在一个文件里、没法复用"
的痛，v2 开始的 MCP 拆解才会有"啊，原来是在解决这个"的瞬间。

先厘清一个最容易误解的点：**LLM 不会执行任何代码**。所谓"调工具"，本质是 LLM 输出一段
结构化的"我想调 X 工具、参数是 Y"的请求，真正执行的永远是你本地的代码。Function calling
就是这套"LLM 提需求 → 你执行 → 把结果还给它 → 它总结"的握手协议。

### 示例代码

```python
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
    ...  # （文件末尾还有思考题的 print，完整见 src/v01_function_call.py）


if __name__ == "__main__":
    main()
```

### 运行示例

```
👤 用户：小黑最近怎么样呀？我有点想它了。

[debug] 第一次 finish_reason = tool_calls          ← LLM 没给文字，而是要求调工具
[debug] 模型要求调用: get_xiaohei_status({})        ← 它甚至自己填好了参数
[debug] 本地执行结果: {'name': '小黑', 'mood': '有点想你', 'hunger': 72, 'last_played_hours': 6}

🤖 助手：小黑这会儿正"有点想你"呢～它已经 6 个小时没人陪玩啦，肚子也有点饿了
（饥饿度 72）。要不要现在去喂喂它、陪它玩一会儿？它一定会超开心的 🐾
```

把这段输出和"LLM 直接瞎编小黑状态"对比就能看出 function calling 的价值：**模型的口才 +
你的真实数据**，两者在这一来一回里拼到了一起。

### 原理以及特点

**核心机制（记住这个两次请求的循环）：**
1. 你把 `messages` + `tools`(schema) 一起发给 LLM。
2. LLM 看了 schema，觉得需要数据，就返回 `finish_reason="tool_calls"` + 它想调的工具名和参数。
3. **你的代码**按名字找到真函数、执行、拿到结果。
4. 你把结果以 `role="tool"` 追加进 `messages`，**再请求一次**。
5. LLM 这次拿到了真实数据，给出自然语言回复。

**优点：**
- 简单直接，一个文件、一个 SDK 就跑通了，没有任何额外进程或协议。
- 对"就这一个程序、就这几个工具"的小场景，完全够用。

**缺点（正是后面要解决的痛点）：**
- **三件套焊死**：工具的 schema、实现、分发表全挤在这一个文件、这一个进程里。
- **无法复用**：另一个程序想用 `get_xiaohei_status`，只能整段拷贝代码——拷少一块就崩。
- **没有标准**：每个人定义工具、组织分发的方式都不一样，工具方和使用方强耦合。
- 工具一多，`TOOLS_SCHEMA` 和 `TOOL_REGISTRY` 两份东西手动同步，极易写错。

适用场景：快速原型、单一程序内的少量私有工具。一旦工具想被"多个程序 / 多个团队"复用，
这套写法就开始痛了——这正是 MCP 登场的理由。

> 思考题（带着这些进 v2）：
> 1. 如果另一个程序也想用 `get_xiaohei_status`，它得拷走哪几样东西？少拷一样会怎样？
> 2. 工具的"说明书(schema)"和"实现"现在是两份分开、靠名字硬连的东西。工具变多以后，
>    这两份会怎样越来越难维护？能不能让"实现"自己就把"说明书"带出来？
> 3. 整个循环里 LLM 真的"碰到"小黑的数据了吗？还是它只是在指挥你的代码去碰？
>    （想清楚这点，就理解了为什么说"LLM 不知道 MCP 存在"。）

---

## V2：把工具拆成独立 MCP Server（先不接 LLM）

v1 留下的痛是：工具的 schema、实现、分发表三件套全焊死在一个文件、一个进程里，没法复用。
v2 动第一刀——把工具搬进一个**独立进程的 MCP Server**，用 MCP 官方 SDK（FastMCP）来写。

这一版我特意**先不接 LLM**。原因是：MCP 的"解耦"和"LLM 调用"是两件独立的事，混在一起学
容易糊。先单独看清楚"工具变成一个谁都能连、能发现、能调用的独立服务"长什么样，下一版再把
LLM 接进来。所以 v2 我们用一个"探针 Client"人肉扮演 LLM 的角色，手动 `list_tools` / `call_tool`。

一个直接回应 v1 思考题2 的惊喜：**你在 v2 里没有手写过一行 JSON schema**。`@mcp.tool()`
装饰器会读函数的类型注解和 docstring，自动把"说明书"生成出来。"让实现自己把说明书带出来"，
就是这个。

### 示例代码

**Server（`src/v02_mcp_server.py`）——只写实现，schema 自动生成：**

```python
from mcp.server.fastmcp import FastMCP

# 给这个 Server 起个名字。Client 连上来 initialize 时会看到它。
mcp = FastMCP("xiaohei-companion")


@mcp.tool()
def get_xiaohei_status(detail: str = "all") -> dict:
    """查询电子宠物小黑此刻的状态，包括心情、饥饿度、距上次陪玩的时间。

    Args:
        detail: all=返回全部状态；mood=只返回心情。
    """
    # 函数体和 v1 几乎一字不差——真正搬家的只是"它住在哪/怎么被找到"。
    # schema 不用手写了，FastMCP 会读类型注解(detail: str)和 docstring 自动生成。
    full = {"name": "小黑", "mood": "有点想你", "hunger": 72, "last_played_hours": 6}
    if detail == "mood":
        return {"name": full["name"], "mood": full["mood"]}
    return full


if __name__ == "__main__":
    # 默认用 stdio 传输：Server 通过标准输入/输出收发 JSON-RPC 消息。
    # 这也是 Claude Desktop / Claude Code 拉起本地 MCP Server 的标准方式。
    mcp.run()
```

**探针 Client（`src/v02_probe.py`）——人肉扮演 LLM，验证 Server 能用：**

```python
import asyncio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# 用 python 把 server 文件当子进程启动，通过它的 stdio 通信
SERVER = StdioServerParameters(command="python", args=["src/v02_mcp_server.py"])


async def main():
    async with stdio_client(SERVER) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()              # 握手：交换协议版本、能力
            print("✅ 已连接 MCP Server，握手完成\n")

            # 动作一：发现工具（schema 是 Server 自动生成的）
            tools = await session.list_tools()
            for t in tools.tools:
                print(f"  - {t.name}: {t.description}")
                print(f"    inputSchema: {t.inputSchema}")

            # 动作二：跨进程调用工具（工具名/参数这里是人肉指定的，v3 换成 LLM 决定）
            result = await session.call_tool("get_xiaohei_status", {"detail": "all"})
            print(f"   返回内容: {result.content[0].text}")


if __name__ == "__main__":
    asyncio.run(main())
```

### 运行示例

```
$ python src/v02_probe.py

✅ 已连接 MCP Server，握手完成

📋 Server 自报的工具列表（schema 是 Server 自动生成的）：
  - get_xiaohei_status: 查询电子宠物小黑此刻的状态，包括心情、饥饿度、距上次陪玩的时间。
    inputSchema: {'type': 'object', 'properties': {'detail': {'default': 'all',
      'title': 'Detail', 'type': 'string'}}, 'title': 'get_xiaohei_statusArguments'}

🔧 手动调用 get_xiaohei_status(detail='all') ...
   返回内容: {"name": "小黑", "mood": "有点想你", "hunger": 72, "last_played_hours": 6}
```

把这段 `inputSchema` 和 v1 里那段几十行手写的 `TOOLS_SCHEMA` 对比——它现在是从函数签名
自动长出来的。这就是 MCP 解耦的第一个红利。

### 原理以及特点

**核心机制：**
- **MCP Server**：用 FastMCP 把普通 Python 函数 `@mcp.tool()` 一标，它就成了一个能被外界
  发现和调用的工具。Server 是个独立进程。
- **传输层（Transport）**：v2 用的是 **stdio**——Client 把 Server 当子进程拉起，双方通过
  标准输入/输出收发消息。（另一种常见传输是 HTTP/SSE，用于远程 Server，后面会提。）
- **协议层（JSON-RPC 2.0）**：MCP 的消息格式是 JSON-RPC。`initialize` / `list_tools` /
  `call_tool` 这些都是协议规定的标准方法名——**这就是"标准"二字的含金量**：任何 Client
  对任何 Server 都用同一套方法名，不再像 v1 那样各写各的。

**优点：**
- 工具和使用方被进程边界彻底解耦，可被任意 MCP Client 复用。
- schema 自动生成，告别 v1 "schema 和实现两份手动同步"的易错点。
- 换语言也不怕：Server 用 Python、Client 用 TypeScript 也能互通，因为它们只靠 JSON-RPC 对话。

**缺点 / 还差一步：**
- 这一版**还没有 LLM**。Server 只会说 MCP，LLM 只会说 function calling，两个世界还没接上。
- "调哪个工具、参数填什么"目前是人肉决定的——这正是 LLM 该干的活。

适用场景：当你想把一组能力做成"对外服务、给多个 Host 复用"时，就该写成 MCP Server。
但要让它真正智能起来，得有个"翻译官"把它接到 LLM——那是 v3。

> 思考题（带着这些进 v3）：
> 1. `list_tools` 拿到的 MCP 工具描述，和 v1 喂给 DeepSeek 的 `tools` 格式长得并不一样。
>    要让 LLM 用上这些工具，中间必然有一层"格式翻译"。这层翻译该写在哪？
> 2. 回看开头那张三角色图：能把 MCP Server 和 LLM 接起来的"翻译官"，应该住在
>    **Host/Client** 里，还是 **Server** 里，还是 **LLM** 里？为什么？
> 3. v1 是"两次请求"的循环，v2 是"list_tools + call_tool"的握手。v3 要把它们缝在一起，
>    你能先在脑子里画出那条完整链路吗？（画出来再看 v3 代码会非常爽。）

---

## V3：MCP Client 桥接 LLM（跑通完整闭环）

v2 把工具拆成了独立 Server，但留下一道鸿沟：**Server 只会说 MCP，LLM 只会说 function
calling，两个世界互不相识**，"调哪个工具、参数填啥"还得人肉。v3 就补上那个居中的"翻译官"
——一个 MCP Client。它左手用 MCP 协议连 Server，右手用 function calling 连 DeepSeek，
把两边缝成你最开始画的那整条闭环。

最该在这一版盯死的一件事：**不是 Server 直接喂给 LLM，而是 Client 居中**。LLM 全程不知道
MCP 存在，Server 全程不知道 LLM 存在——这正是开篇那张三角色图、也是你最初理解里需要校正
的地方。

**关于代码组织（v3 的一次重构）**：为了让"Client / Server 真正分家"看得见，这一版我们把它们
彻底拆成两个文件、放进两个终端独立运行。要做到这点，**传输方式必须从 stdio 换成 HTTP**：

| | stdio（v2） | streamable-http（v3） |
|---|---|---|
| 谁启动 Server | Client 把它当**子进程**拉起 | Server **自己常驻**在一个终端 |
| 进程关系 | 一个进程树、一个终端 | 两个独立进程、两个终端 |
| Client 怎么连 | 通过子进程的 stdin/stdout | 通过 URL `http://127.0.0.1:8000/mcp` |
| 像什么 | 像"调用一个本地脚本" | 像"调用一个后端服务" |

注意：**换传输不影响上层逻辑**——`list_tools` / `call_tool` / 翻译循环全都一字不改，
变的只是"Client 用哪种管道连上 Server"。这本身就是 MCP 分层的好处：协议层和传输层解耦。

### 完整链路（两终端版）

```
终端1: python src/v03_mcp_server.py      ← Server 常驻，监听 :8000，每次被调用打一行 [SERVER] 日志
终端2: python src/v03_mcp_client_llm.py  ← Client 连过去，跑下面这条闭环

①Client 连上常驻 Server → list_tools 拿到 MCP 工具
②【翻译】MCP 工具格式 ──→ DeepSeek tools 格式
③Client 把 messages + tools 发给 LLM
④LLM 返回 tool_calls（要调哪个工具、参数）
⑤【翻译回去】Client 用 MCP 的 call_tool 请求 Server 执行（请求"飞"到终端1）
⑥结果回填 messages，再请求一次
⑦LLM 给出自然语言回复
```

### 示例代码

**Server（`src/v03_mcp_server.py`）——常驻 HTTP 服务，工具和 v2 完全一样：**

```python
import logging
from mcp.server.fastmcp import FastMCP

logging.basicConfig(level=logging.INFO, format="%(asctime)s [SERVER] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("xiaohei-server")

mcp = FastMCP("xiaohei-companion")           # 默认监听 127.0.0.1:8000，路径 /mcp


@mcp.tool()
def get_xiaohei_status(detail: str = "all") -> dict:
    """查询电子宠物小黑此刻的状态，包括心情、饥饿度、距上次陪玩的时间。"""
    log.info(f"📥 收到调用 get_xiaohei_status(detail={detail!r})")   # HTTP 下可放心打日志
    full = {"name": "小黑", "mood": "有点想你", "hunger": 72, "last_played_hours": 6}
    result = {"name": full["name"], "mood": full["mood"]} if detail == "mood" else full
    log.info(f"📤 返回 {result}")
    return result


if __name__ == "__main__":
    log.info("MCP Server 启动，监听 http://127.0.0.1:8000/mcp （Ctrl+C 退出）")
    mcp.run(transport="streamable-http")     # ← 关键：选 HTTP 传输，Server 才会常驻
```

**Client（`src/v03_mcp_client_llm.py`）——连过去，当双语翻译官：**

```python
import asyncio, json, logging, os
from dotenv import load_dotenv
from openai import OpenAI
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client   # ← 不再是 stdio_client

load_dotenv()
BASE_URL, MODEL = "https://api.deepseek.com", "deepseek-chat"
SERVER_URL = "http://127.0.0.1:8000/mcp"                       # ← 连的是 URL，不再拉子进程
llm = OpenAI(api_key=os.environ.get("DEEPSEEK_API_KEY"), base_url=BASE_URL)


def mcp_tools_to_openai(mcp_tools) -> list:
    """★ 翻译官核心 ★ 字段改名 + 直接搬运（两边都是 JSON Schema）。"""
    return [
        {"type": "function", "function": {
            "name": t.name, "description": t.description, "parameters": t.inputSchema,
        }}
        for t in mcp_tools.tools
    ]


async def chat_once(session, user_input):
    openai_tools = mcp_tools_to_openai(await session.list_tools())       # ①+②
    messages = [
        {"role": "system", "content": "你是一个温柔的情感陪伴助手……回答关于小黑的问题前，"
         "必须先用工具查它的真实状态，再用温暖的口吻转达。"},
        {"role": "user", "content": user_input},
    ]
    first = llm.chat.completions.create(model=MODEL, messages=messages, tools=openai_tools)  # ③
    choice = first.choices[0]
    if not choice.message.tool_calls:
        return choice.message.content
    messages.append(choice.message)
    for tc in choice.message.tool_calls:                                 # ④+⑤
        fn_name, fn_args = tc.function.name, json.loads(tc.function.arguments)
        mcp_result = await session.call_tool(fn_name, fn_args)           # 请求飞到终端1
        messages.append({"role": "tool", "tool_call_id": tc.id, "content": mcp_result.content[0].text})
    second = llm.chat.completions.create(model=MODEL, messages=messages, tools=openai_tools)  # ⑥+⑦
    return second.choices[0].message.content


async def main():
    # 注意：连的是已经常驻的 Server，不再由 Client 拉起
    async with streamablehttp_client(SERVER_URL) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            print(await chat_once(session, "小黑最近怎么样呀？我有点想它了。"))


if __name__ == "__main__":
    asyncio.run(main())
```

（完整可运行版本含分步 [CLIENT] 日志和"Server 没起时的友好报错"，见两个 `src/v03_*.py` 文件。）

### 运行示例（两个终端并排看）

**终端 1（Server，先启动、挂住别关）：**
```
$ python src/v03_mcp_server.py
10:21:03 [SERVER] MCP Server 启动，监听 http://127.0.0.1:8000/mcp （Ctrl+C 退出）
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
                                  ↓ 这里挂住等连接 ↓
10:21:47 [SERVER] 📥 收到调用 get_xiaohei_status(detail='all')   ← 请求从终端2飞过来了！
10:21:47 [SERVER] 📤 返回 {'name': '小黑', 'mood': '有点想你', 'hunger': 72, 'last_played_hours': 6}
```

**终端 2（Client，后启动）：**
```
$ python src/v03_mcp_client_llm.py
10:21:46 [CLIENT] 已连接到独立运行的 MCP Server（http://127.0.0.1:8000/mcp）

👤 用户：小黑最近怎么样呀？我有点想它了。

10:21:46 [CLIENT] 从 Server 发现 1 个工具，已翻译成 function calling 格式
10:21:46 [CLIENT] → 第一次请求 LLM（带上工具清单）
10:21:47 [CLIENT] ← LLM 返回 finish_reason = tool_calls
10:21:47 [CLIENT] LLM 决定调用 get_xiaohei_status({}) → 通过 MCP 发往 Server（看终端1日志）
10:21:47 [CLIENT] ← Server 返回 {"name": "小黑", "mood": "有点想你", "hunger": 72, "last_played_hours": 6}
10:21:47 [CLIENT] → 第二次请求 LLM（这次带上了工具结果）

🤖 助手：小黑这会儿正"有点想你"呢～它 6 个小时没人陪玩啦，肚子也有点饿了（饥饿度 72）。
要不要现在去喂喂它、陪它玩一会儿？它一定会超开心的 🐾
```

把两个终端并排看，那一刻最直观：终端 2 第④步 LLM 一决定调用，请求就"飞"到终端 1 被执行
（📥/📤 那两行）。**两个进程真正分家了**——这正是你想要的效果，也是真实生产里 Host 和
远程 MCP Server 的关系。最终用户体验和 v1 毫无差别，但工具早已是独立、可复用的服务。

### 原理以及特点

**核心机制：Client 是双语翻译官。** 它维护两条独立的对话通道：
- 对 **LLM**：走 HTTP + function calling 协议（`tools` / `tool_calls` / `role:"tool"`）。
- 对 **Server**：走 MCP 协议（`list_tools` / `call_tool`）。这一版底下的传输管道是
  **streamable-http**，所以 Server 能独立常驻；v2 用的则是 **stdio**。

中间靠 `mcp_tools_to_openai()` 把两边的格式对齐。能对得这么轻松，是因为**两边的"参数说明书"
都是 JSON Schema**——这是理解"MCP 与 Function Call 关系"的关键：

> **Function Calling 是 LLM 与程序之间的底层机制；MCP 是工具与 Host 之间的上层标准。
> MCP 没有取代 function calling，而是坐在它之上，多管了"工具如何被发现、被复用、被标准化"。**

**关于传输层（v3 重构带出的新知识点）：** MCP 把"协议"和"传输管道"分开了。同一套 MCP 协议
（initialize / list_tools / call_tool）可以跑在不同管道上：

- **stdio**：Client 把 Server 当子进程拉起，靠 stdin/stdout 通信。适合"本地、单机、Host 自己
  管理 Server 生命周期"的场景（Claude Desktop 启动本地 Server 就是这种）。
- **streamable-http**：Server 是常驻 HTTP 服务，Client 用 URL 连。适合"远程 Server、多个
  Client 共享、Server 独立部署运维"的场景。

换传输只改了两处：Server 的 `mcp.run(transport=...)`，和 Client 用 `stdio_client` 还是
`streamablehttp_client`。**上层翻译循环一行没动**——这就是分层的价值。

---

## V4：补齐三大原语（Tools + Resources + Prompts）

到 v3 为止我们只用了 **Tools**。但 MCP 协议其实定义了**三种**给 LLM 提供能力的原语。很多人
（包括最初的你）以为 MCP ≈ "远程函数调用"，那只看到了 Tools 一种。v4 把另外两种补上，
你就能完整回答"MCP 协议有哪些"了。

三者的区别**不在长相**（装饰器写法很像），而在 **"由谁决定使用它"**——这是理解 MCP 协议
设计的题眼：

| 原语 | 由谁控制 | 是什么 | 类比 |
|------|---------|--------|------|
| **Tools** | **模型**决定调用 | 可执行的动作（可能改变世界） | 函数调用 |
| **Resources** | **应用(Host)**决定注入 | 只读的上下文数据 | `@` 引用一个文件 |
| **Prompts** | **用户**决定触发 | 预置的对话模板 / 话术 | 斜杠命令 `/comfort` |

一句话记牢：**Tool 是模型主动调的"动作"，Resource 是应用喂进去的"资料"，Prompt 是用户
点出来的"模板"。** 三个控制权分属模型、应用、用户，所以不能互相替代。

我们的场景里正好各放一个：
- Tool：`get_xiaohei_status` —— 查小黑**此刻**的实时状态（要"执行"一次查询）。
- Resource：`diary://xiaohei/recent` —— 小黑的**成长日记**（一份只读资料，被读取、当背景）。
- Prompt：`comfort_me(user_feeling)` —— 一键生成"安慰想念小黑的主人"的对话开场。

### 示例代码

**Server（`src/v04_mcp_server.py`）——三个装饰器，三种语义：**

```python
import logging
from mcp.server.fastmcp import FastMCP

logging.basicConfig(level=logging.INFO, format="%(asctime)s [SERVER] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("xiaohei-server")
mcp = FastMCP("xiaohei-companion")


# 原语一：Tool —— 模型主动调用的"动作"
@mcp.tool()
def get_xiaohei_status(detail: str = "all") -> dict:
    """查询电子宠物小黑此刻的实时状态（心情、饥饿度、距上次陪玩时间）。"""
    full = {"name": "小黑", "mood": "有点想你", "hunger": 72, "last_played_hours": 6}
    return {"name": full["name"], "mood": full["mood"]} if detail == "mood" else full


# 原语二：Resource —— 应用注入的"只读上下文资料"，用 URI 标识，像文件
@mcp.resource("diary://xiaohei/recent")
def xiaohei_diary() -> str:
    """小黑最近几天的成长日记（只读资料）。"""
    return ("6/24 学会用爪子扒开零食罐，得意了一整天。\n"
            "6/25 主人加班没回家，它趴在门口等到睡着。\n"
            "6/26 下雨，对着窗户发呆，有点蔫。\n"
            "6/27 早上很精神，但到现在没人陪玩，开始想主人了。")


# 原语三：Prompt —— 用户触发的"预置模板"，参数由用户填
@mcp.prompt()
def comfort_me(user_feeling: str = "有点想小黑") -> str:
    """一键生成'安慰想念小黑的主人'的对话开场。"""
    return (f"我现在{user_feeling}。请你用温柔的口吻安慰我，"
            "并结合小黑此刻的真实状态、以及它最近的成长日记，让我安心一点。")


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
```

**Client（`src/v04_mcp_client_llm.py`）——让三种原语各按各的方式协同：**

```python
async def run(session, user_feeling):
    tools     = await session.list_tools()
    resources = await session.list_resources()
    prompts   = await session.list_prompts()      # 三类清单都能列

    messages = [{"role": "system", "content": "你是一个温柔的情感陪伴助手……"}]

    # ① Prompt（用户触发）：把预置话术展开成对话起点
    prompt = await session.get_prompt("comfort_me", {"user_feeling": user_feeling})
    for m in prompt.messages:
        messages.append({"role": m.role, "content": m.content.text})

    # ② Resource（应用注入）：我们 Host 主动读日记、塞进上下文（LLM 没要求）
    diary = await session.read_resource("diary://xiaohei/recent")
    messages.insert(1, {"role": "system", "content": "【小黑的成长日记】\n" + diary.contents[0].text})

    # ③ Tool（模型自调）：把工具给 LLM，调不调由它决定（v3 那套 while 循环）
    openai_tools = mcp_tools_to_openai(tools)
    while True:
        resp = llm.chat.completions.create(model=MODEL, messages=messages, tools=openai_tools)
        msg = resp.choices[0].message
        if not msg.tool_calls:
            return msg.content
        messages.append(msg)
        for tc in msg.tool_calls:
            result = await session.call_tool(tc.function.name, json.loads(tc.function.arguments))
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result.content[0].text})
```

注意三种原语进入对话的**入口完全不同**：Prompt 走 `get_prompt`、Resource 走 `read_resource`、
Tool 走 `list_tools`+`call_tool`。这正是协议把它们分开的体现。

### 运行示例

**终端 1（Server）** 会按"被触发的方式"依次打印三类日志：
```
10:40:11 [SERVER] 📝 [Prompt] comfort_me(user_feeling='今天加班到很晚，特别想小黑') —— 被用户取用
10:40:11 [SERVER] 📖 [Resource] diary://xiaohei/recent —— 被应用读取
10:40:13 [SERVER] 🔧 [Tool] get_xiaohei_status(detail='all') —— 模型决定调用
```

**终端 2（Client）**：
```
👤 用户触发了「安慰一下我」(comfort_me)，心情：今天加班到很晚，特别想小黑

10:40:11 [CLIENT] Server 提供：1 个 Tool、1 个 Resource、1 个 Prompt
10:40:11 [CLIENT] ① 取用 Prompt: comfort_me（模拟用户点了预置话术）
10:40:11 [CLIENT] ② 读取 Resource: diary://xiaohei/recent（应用主动注入上下文）
10:40:11 [CLIENT] ③ 进入 LLM 循环，工具是否被调用由模型自己决定
10:40:12 [CLIENT]    模型决定调用 Tool: get_xiaohei_status({})

🤖 助手：辛苦啦，加班到这么晚～小黑也在惦记你呢。我刚看了下，它这会儿"有点想你"，
6 个小时没人陪玩、肚子也有点饿了（饥饿度 72）。其实它这几天都很乖：前天下雨对着窗户
发呆，昨天你没回家它就趴门口等到睡着…… 它一直在等你。早点回家抱抱它，也抱抱自己 🐾
```

看这段回复：它**同时**用上了三种原语——开场来自 Prompt，"前天下雨/昨天等门"来自 Resource
（日记），"有点想你/饥饿度72"来自 Tool（实时状态）。三股信息在一次回复里汇合。

### 原理以及特点

**为什么非要分三种？因为"控制权"必须分给不同角色：**
- 有些能力**只能模型按需调**（要不要查实时状态，得它读了上下文才知道）→ Tool。
- 有些数据**该由应用决定喂不喂、喂多少**（日记可能很长，Host 要做裁剪/选择）→ Resource。
- 有些操作**该由用户显式发起**（"安慰我"这种话术，用户点了才触发，不该模型自作主张）→ Prompt。

把它们混成一种（比如全做成 Tool），就会出现"模型擅自读了本不该读的资料""用户想要的固定
话术却要靠提示模型去猜"这类错位。MCP 用三原语把边界划清楚。

**还有两个常被忽略的点：**
- **Resource 用 URI 标识**（`diary://xiaohei/recent`），像文件系统——可以有层级、可枚举、
  甚至带参数模板（`diary://xiaohei/{date}`），天然适合"挂一堆资料供选取"。
- **Prompt 放在 Server 而非 client**：意味着话术本身成了"可分发的资产"，换任何 Host 都能用，
  不必每个应用重写一遍。

**优点：** 协议表达力完整——动作、资料、模板各得其所，边界清晰、各自可复用。
**适用场景：** 任何稍复杂的 MCP Server 都会三者搭配：Tool 干活、Resource 供料、Prompt 提供
高频入口。

> 思考题（带着这些进 v5）：
> 1. 同样是"给 LLM 喂信息"，为什么日记做成 Resource、查状态做成 Tool？把日记也写成
>    `read_diary` 工具会有什么坏处？（提示：谁决定读、读多少、会不会被模型滥用。）
> 2. `comfort_me` 放在 Server 里，别的 Host 也能复用这套话术。写死在 client 会损失什么？
> 3. 我们从 v1 到 v4 一直在用**自己写的 client**。凭什么相信一个**别人写的现成 Host**
>    （Claude Desktop / Claude Code）也能发现并用上我们这三种原语？v5 就来验证这件事——
>    这也是 MCP 相对 Function Call 的终极价值。

---

## V5：同一个 Server 挂进真实 Host（标准的终极价值）

### v3 已经分进程了，v5 还有什么不同？

关键差别在"**谁写的**"：

- **v3**：client 和 server 是两个进程，但**两边都是我们自己写的**。它只证明了"能拆成两个
  进程"——拆开的两半仍是同一作者、互相认识。
- **v5**：拿**同一个 server、一行不改**，塞进一个**别人写的、素未谋面的 Host**。如果不写
  任何 client 代码就能用起来，才证明了 MCP 真正的价值——**标准带来的互操作性**。

```
v3：自产自销  —— server 和 client 都我写，能分进程        （证明"可解耦"）
v5：别人的 Host 用我的 server，我没写一行 client 代码      （证明"标准通用、可复用"）
```

这正是 Function Call 给不了的：v1 的工具想给别人用得拷代码；v5 里别人的程序**从没听说过**
我们的 server，却能直接用上——靠的就是双方都遵守 MCP 标准。

### 这一版我们写了什么？几乎什么都没写

- `src/v05_mcp_server.py`：和 v4 的 server **业务完全一样**，只把最后一行传输从
  `streamable-http` 换回 **stdio**（`mcp.run()`），好让 Host 自己把它当子进程拉起。
- `.mcp.json`（从 `.mcp.json.example` 复制启用）：**这就是 v5 的全部"client"**——一段配置，
  告诉 Host"有这么个 server，用这个命令启动它"。

```json
{
  "mcpServers": {
    "xiaohei-companion": {
      "command": "/绝对路径/.venv/bin/python",
      "args": ["/绝对路径/src/v05_mcp_server.py"]
    }
  }
}
```

**注意我们没写的东西**：没有 `list_tools`、没有 `mcp_tools_to_openai` 翻译、没有 LLM 循环、
没有 `call_tool`。这些 v3/v4 里我们亲手写的活，**全部由 Claude Code 这个 Host 内置实现了**。
我们只是"声明 server + 登记一下"。

### 启用步骤（在你机器上验证）

1. 复制配置：把 `.mcp.json.example` 改名为 `.mcp.json`（或运行
   `claude mcp add xiaohei-companion -- /绝对路径/.venv/bin/python /绝对路径/src/v05_mcp_server.py`）。
2. **重启 Claude Code**，在本目录开新会话，按提示**批准** `xiaohei-companion` 这个 server。
3. 用 `/mcp` 命令查看——你会看到 Host 列出了它发现的 **Tool（get_xiaohei_status）**。
4. 直接问："**小黑现在怎么样？**" —— Claude（而不是我们的代码）会自动调用工具，
   你能在回复里看到它用上了小黑的真实状态。

### 运行示例（在 Claude Code 里，不再有我们的 client）

```
你：小黑现在怎么样？

Claude Code（Host）内部自动完成：
  - tools/list  → 发现 get_xiaohei_status
  - 翻译成它自己的工具格式，交给模型
  - 模型决定调用 → tools/call → 我们的 v05 server 执行
  - 结果回填 → 模型给出回复

Claude：小黑这会儿"有点想你"呢，已经 6 小时没人陪玩、还有点饿（饥饿度 72）……
```

同一个 server，v3 里被我们自己的 Python client 用、v5 里被 Claude Code 用，**server 端
一个字没改**。这就是"一次编写，到处可用"。

### 原理以及特点

**为什么能即插即用？** 因为 Host 和 Server 之间只靠 **MCP 标准**对话——标准的握手
（initialize）、标准的发现（tools/resources/prompts list）、标准的调用（call）。任何遵守标准
的两端，哪怕互不认识、不同语言、不同团队，都能拼上。这就是开篇那个 "USB-C" 比喻的兑现。

---

## 收尾：Function Call vs MCP，到底什么关系？

一路走下来，这个问题的答案已经长在代码里了。先破一个最常见的误解：**它们不是二选一、不是
谁取代谁**。

> **Function Calling 是"地基"，MCP 是盖在它上面的"标准化楼房"。**
> 模型要调用外部能力，靠的始终是 function calling（v1 那套两次请求）。MCP 没有取代它——
> v3 的翻译函数恰恰证明，MCP 工具最后还是变回 function calling 喂给模型。MCP 多管的是
> function calling **不管的那些事**：工具如何被发现、被复用、被不同程序共享、还配套了
> Resources / Prompts。

| 维度 | 纯 Function Call（v1） | MCP（v2~v5） |
|------|----------------------|--------------|
| 本质 | 模型与单个程序之间的**调用机制** | 工具与任意 Host 之间的**互操作标准** |
| 工具住在哪 | 焊死在你的应用代码里 | 独立的 Server 进程 |
| 能否跨程序复用 | 不能，要拷代码 | 能，任何 MCP Host 即插即用 |
| schema 谁写 | 手写，还要和实现同步 | SDK 从函数签名自动生成 |
| 提供的能力种类 | 只有"工具调用" | Tools + Resources + Prompts 三原语 |
| 谁发现工具 | 你在代码里硬编码 tools 列表 | Host 运行时 `list` 动态发现 |
| 进程 / 部署 | 单进程 | 可本地子进程(stdio)、可远程服务(http) |
| 适合 | 单应用、少量私有工具、快速原型 | 工具要被多端/多团队复用、要标准化 |

**一句话记牢两者关系：**

> **没有 function calling，模型根本不会"调工具"；没有 MCP，每个工具都得为每个应用重写一遍。
> MCP = function calling + 一套让工具可被发现、可复用、可标准化共享的协议。**

### 整条学习路线回看

- **v1**：手写 function calling，痛在"工具三件套焊死、没法复用"。
- **v2**：拆出独立 MCP Server，schema 自动生成，但还没接 LLM。
- **v3**：写 Client 当翻译官，跑通 Host→LLM→Server 闭环；并拆成两终端看清 stdio vs http。
- **v4**：补齐 Tools / Resources / Prompts 三原语，看清"谁控制"的分工。
- **v5**：同一个 Server 挂进真实 Host，零 client 代码即插即用——兑现标准的价值。

至此，你最初的三个目标都落地了：① MCP 协议有哪些（三原语 + 传输层，见 v4/v3）；
② 自建 Server 跑通完整流程（v2→v3）；③ Function Call 与 MCP 的区别（本节 + 全程对比）。

**优点：**
- 真正跑通了"发现→决策→执行→回复"的闭环，且工具完全解耦、可换可复用。
- 换工具不动 Client（只要还是 MCP Server），换 LLM 不动 Server（只要 Client 会翻译）。

**缺点 / 还差一步：**
- 目前只用到了 MCP 三原语里的 **Tools**。还有 **Resources**（只读上下文数据）和 **Prompts**
  （预置模板）没登场——"小黑的成长日记"这种只读资料，用 Tool 表达其实并不贴切。
- 我们用的还是自己写的 Client。凭什么相信"别人写的 Host"也能用我们的 Server？（v5 验证。）

适用场景：任何"想让 LLM 用上一组可复用能力"的应用，这就是标准骨架。生产里你会用现成的
Host（Claude Desktop / Cline / 自研 Agent），但内部的翻译循环和这版一模一样。

> 思考题（带着这些进 v4）：
> 1. 整条链路里 LLM 和 Server 直接说过话吗？还是全靠 Client 居中转述？（这题想透，
>    "LLM 不知道 MCP 存在"就彻底刻进脑子了。）
> 2. "小黑的成长日记"是一份**只读、供参考**的资料，不是一个"动作"。硬把它包成一个
>    `read_diary` Tool 有什么别扭？Resources 想解决的就是这个——它和 Tool 的语义差在哪？
> 3. 如果想让用户一键发起"帮我安慰一下想小黑的我"这种固定话术，是该写进代码，
>    还是交给 MCP 的 Prompts？为什么把它放进 Server 而不是 Client 更好复用？
