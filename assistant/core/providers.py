"""各家 OpenAI 兼容接口的预设：地址、默认模型、价格，和这家接口上要特别处理的地方。纯数据，不引用项目里别的模块（config 要用它）。
.env 里写 MONIKA_LLM=名字 就用这一家；只填了 MONIKA_LLM_BASE_URL 的，按地址认出是哪家（认不出就照最普通的 OpenAI 写法发）。

每一项：
- base：接口地址；model：没填 MONIKA_LLM_MODEL 时用的模型（聚合平台和本地的没有默认，必须自己填）
- think：这家怎么开关思考（llm.THINK 里的名字）；没有这一项 = 不传任何思考参数
- max_key：输出长度的参数名，默认 max_tokens
- blind：看不了图的模型
- context：上下文窗口（token），历史按它收紧（core/history.fit）；不写就照 Claude 的阈值。.env 的 MONIKA_LLM_CONTEXT 优先
- no_tools：在这个接口里不能调工具的模型（她只能聊天，用不了操作电脑、记忆、提醒）；写法和 blind 一样，模型名要写全。.env 的 MONIKA_LLM_TOOLS=0/1 优先
- prices：{模型: (输入, 输出, 缓存读)}，美元 / 百万 token，"*" = 这家所有模型。分时段的按贵的时段写，宁可多算
- clean_schema：工具的参数定义里这家不认的写法要去掉
- auto_cache：模型名以这些开头的，请求最外层带 cache_control（对方自动缓存，聚合平台转到 Claude 时要自己开）
- cost_key：usage 里这家算好的实际花费的字段名（美元）；有就用它，不按价格表算
- note：用这家时启动时打印一行的提醒
- errors：{出错文字里的一段: 一句人话}，出错时把人话接在原文后面
数字和规则查自各家官方文档，会过时：过时了改这里。**都还没用真 key 试过**。
国产模型只做 DeepSeek 这一家的预设；别的家自己填 MONIKA_LLM_BASE_URL，照最普通的写法发。
"""
PRESETS = {
    "deepseek": {
        "base": "https://api.deepseek.com", "model": "deepseek-flash", "think": "deepseek",
        "blind": ("deepseek-v4-pro",),
        "prices": {"deepseek-flash": (0.30, 1.20, 0.006), "deepseek-v4-pro": (1.32, 3.96, 0.044)},
    },
    # 这个接口里新模型调工具时思考必须是 none；gpt-6 的 astra / sol 在这个接口里不能调工具（要 Responses 接口，没做）。
    # no_tools：官方文档点名这两个在这个接口里不能调工具；同系列别的型号文档没说清，拿不准的在 .env 写 MONIKA_LLM_TOOLS=0
    "openai": {
        "base": "https://api.openai.com/v1", "model": "gpt-5.6-terra", "think": "openai", "max_key": "max_completion_tokens",
        "no_tools": ("gpt-6-astra", "gpt-6.1-sol"),
        "prices": {"gpt-5.6-terra": (2.00, 12.00, 0.20), "gpt-6-luna": (0.10, 0.50, 0.01), "gpt-5.4-mini": (0.75, 4.50, 0.075)},
    },
    "gemini": {
        "base": "https://generativelanguage.googleapis.com/v1beta/openai", "model": "gemini-helium", "think": "low", "clean_schema": True,
        "prices": {"gemini-helium": (1.50, 7.50, 0.075), "gemini-4-carbon": (4.00, 20.00, 0.20),
                   "gemini-3.5-flash-lite": (0.30, 2.50, 0.03), "gemini-3.8-flash": (0.75, 3.75, 0.075)},
    },
    # 带 ~ 的是 OpenRouter 的「永远指向最新」别名（文档里自动缓存的例子用的就是它）。usage.cost 的单位文档写 credits，按 1 credit = 1 美元算
    "openrouter": {"base": "https://openrouter.ai/api/v1", "think": "openrouter", "auto_cache": ("anthropic/", "~anthropic/"), "cost_key": "cost"},
    # 兼容端点没法在请求里设上下文长度（官方原话）：默认 4k～32k（看显存），她的提示加工具定义有上万 token，会被悄悄截断，所以启动时提醒。
    # 思考开关没写进 think：对不支持思考的模型传 reasoning_effort 多半 400（社区报告，官方没写），要的自己在 .env 写 MONIKA_LLM_THINK=ollama
    "ollama": {
        "base": "http://localhost:11434/v1", "prices": {"*": (0.0, 0.0, 0.0)}, "context": 64000,
        "note": "Ollama 的兼容接口没法在请求里设上下文长度，默认只有 4k～32k（看显存），她的提示加工具定义有上万 token，会被悄悄截断。"
                "启动 ollama 服务前设 OLLAMA_CONTEXT_LENGTH=64000（官方建议做 agent 至少 64000），用 `ollama ps` 看 CONTEXT 一栏；设的不是 64000 的话，在 .env 写 MONIKA_LLM_CONTEXT=实际的值（历史按它裁）。用 ollama.com 云端的不用管。",
        "errors": {"does not support tools": "这个模型不支持调工具，换一个带 tools 能力的（`ollama show 模型名` 看 Capabilities）。",
                   "does not support thinking": "这个模型不支持思考，去掉 .env 里的 MONIKA_LLM_THINK=ollama。"},
    },
}
HOSTS = {"deepseek.com": "deepseek", "openai.com": "openai", "googleapis.com": "gemini", "openrouter.ai": "openrouter", ":11434": "ollama"}


def pick(name: str, base: str) -> tuple[str, dict]:
    """(哪一家, 它的预设)。名字优先；没写名字就看地址；都对不上是 ("", {})。"""
    name = (name or "").strip().lower()
    if name not in PRESETS:
        name = next((who for host, who in HOSTS.items() if host in (base or "")), "")
    return name, PRESETS.get(name, {})
