"""用哪家的模型。默认是 Anthropic 的 Claude（官方 SDK）；.env 里写了 MONIKA_LLM=哪一家 或 MONIKA_LLM_BASE_URL 就走 OpenAI 兼容接口
（OpenAI、DeepSeek、Gemini、OpenRouter、本地的 Ollama 等，都是 POST {地址}/chat/completions）。

别的模块只认 Anthropic 那一种写法（client.messages.create / .stream、content 块、stop_reason、usage），
这里的 Compat 对外长得一样，进出各翻译一次：大脑、历史、整理记忆都不用知道背后是哪家。

各家不一样的地方分两层处理：
- 每家特有的（地址、怎么开关思考、参数名、价格、看不看得了图）在 core/providers.py 的预设表里，这里照表办；
- "兼容"接口实际上处处有出入的（流式工具调用怎么分片、空参数、content 为空、结束原因、出错藏在 200 里）在这里统一兜住，不按家写。

对方回答里多出来的东西（推理内容、思考签名等）各家字段都不一样，而且多数要求调工具时原样带回、不带就 400：
所以不去认字段，凡是标准字段以外还有东西的，整条消息原样存进历史（provider_raw 块），下次原样发回。

兼容接口上没有的东西，在这里去掉而不是报错：
- 提示缓存标记（cache_control）：各家自己自动缓存，读到的量从 usage 里取（OpenRouter 转 Claude 时在请求最外层带一个）
- Anthropic 服务端的联网搜索工具：不传（她还有自己的浏览器可以搜）
- 结构化输出（output_config.format）：换成 response_format=json_object，并把格式要求写进 system（json_schema 不是每家都有）
- 看不了图的模型：图片换成一句话
- 不能调工具的模型（预设表 no_tools / MONIKA_LLM_TOOLS=0）：请求里不带 tools
"""
import json
import os
import re
import sys
import time
from types import SimpleNamespace as NS

from config import COMPAT, LLM, LLM_BASE, LLM_PRESET

KEY_ENV = "MONIKA_LLM_KEY"
NO_IMAGE = "（这里有一张图，但现在用的模型看不了图）"
MAX_KEY = os.environ.get("MONIKA_LLM_MAX_TOKENS_KEY") or LLM_PRESET.get("max_key", "max_tokens")
STOP = {"stop": "end_turn", "tool_calls": "tool_use", "length": "max_tokens", "content_filter": "refusal", "sensitive": "refusal"}
# 每家怎么开关思考：think=True 是"这次要认真想"（动手前重想、整理记忆），False 是"少想、快点开口"（闲聊、动手中间每一步）。
# 关不掉的家只能调浅。OpenAI 的新模型在这个接口里调工具时只能是 none。
THINK = {
    "deepseek": lambda think: {"thinking": {"type": "enabled" if think else "disabled"}},
    "openai": lambda think: {"reasoning_effort": "none"},
    "low": lambda think: {} if think else {"reasoning_effort": "low"},
    "openrouter": lambda think: {} if think else {"reasoning": {"effort": "low"}},
    "ollama": lambda think: {} if think else {"reasoning_effort": "none"},  # 文档：none 就是关；不支持思考的模型会 400，所以预设里不默认开
}
STYLE = os.environ.get("MONIKA_LLM_THINK") or LLM_PRESET.get("think", "")
THINKS = STYLE in THINK and STYLE != "openai"  # 想和不想有区别：大脑据此决定"动手前重想一遍"值不值得
STAYS = {"low", "openrouter"}  # 这几种"少想"只是调浅，模型还是会先想一会儿
QUIET = not COMPAT or (STYLE in THINK and STYLE not in STAYS)  # 关得掉思考：只要一两个字的小判断（说完了没有）才能只给几个 token
PLAIN = {"role", "content", "tool_calls", "refusal", "annotations", "audio", "function_call"}  # assistant 消息的标准字段
CALL_PLAIN = {"index", "id", "type", "function"}
# Gemini 等不认的 JSON Schema 写法（工具的参数定义里有就去掉）
SCHEMA_DROP = {"$schema", "additionalProperties", "exclusiveMinimum", "exclusiveMaximum", "patternProperties", "propertyNames", "unevaluatedProperties", "not"}
# 限流、对面临时出错、连不上：等一下再试，最多 RETRIES 次（Anthropic 的 SDK 自己会重试，这里补上一样的）
RETRIES, RETRY_ON, RETRY_WAIT = 2, {408, 409, 429, 500, 502, 503, 504, 529}, 8.0


def _price_env() -> tuple | None:
    try:
        p = tuple(float(x) for x in os.environ.get("MONIKA_LLM_PRICE", "").split(","))
    except ValueError:
        return None
    return p if len(p) in (2, 3) else None


PRICE = _price_env()


def price(model: str) -> tuple | None:
    """这个模型的价：(输入, 输出[, 缓存读])，美元 / 百万 token。.env 里的 MONIKA_LLM_PRICE 优先，其次预设表；都没有是 None（按最贵的算）。"""
    table = LLM_PRESET.get("prices", {})
    return PRICE or table.get(model) or table.get("*")


def sees(model: str) -> bool:
    """这个模型看不看得了图。MONIKA_LLM_VISION=0/1 说了算，没说看预设表。"""
    if os.environ.get("MONIKA_LLM_VISION") in ("0", "1"):
        return os.environ["MONIKA_LLM_VISION"] == "1"
    return model not in LLM_PRESET.get("blind", ())


def tools_ok(model: str) -> bool:
    """这个模型在这个接口里能不能调工具。MONIKA_LLM_TOOLS=0/1 说了算，没说看预设表。不能的，请求里不带工具。"""
    if os.environ.get("MONIKA_LLM_TOOLS") in ("0", "1"):
        return os.environ["MONIKA_LLM_TOOLS"] == "1"
    return model not in LLM_PRESET.get("no_tools", ())


def window() -> int:
    """别家模型的上下文窗口（token）。MONIKA_LLM_CONTEXT 说了算，没说看预设表的 context；不知道是 0，照 Claude 的阈值，不另外收紧。"""
    if not COMPAT:
        return 0
    v = os.environ.get("MONIKA_LLM_CONTEXT", "").strip()
    return int(v) if v.isdigit() else int(LLM_PRESET.get("context", 0))


JSON_TYPES = {"object": dict, "array": list, "string": str, "integer": int, "number": (int, float), "boolean": bool}


def problems(data, schema: dict, path: str = "") -> list[str]:
    """data 哪里不合 schema，合格是空列表。别家只保证回的是 JSON、不保证照格式（Claude 的严格格式输出不会错，查了也只是白查一遍）。
    只查类型和可选值：字段缺了、多了，读的一方本来就按默认值处理（.get），不值得为它重写一次；类型错了才会读坏（把字符串当列表逐字读）。"""
    where, want = path or "最外层", schema.get("type")
    if want and (not isinstance(data, JSON_TYPES.get(want, object)) or isinstance(data, bool) and want in ("integer", "number")):
        return [f"{where} 应该是 {want}，实际是 {type(data).__name__}"]
    if "enum" in schema and data not in schema["enum"]:
        return [f"{where} 只能是 {'、'.join(map(str, schema['enum']))} 之一，实际是 {data!r}"]
    if isinstance(data, dict):
        return [x for k, sub in schema.get("properties", {}).items() if k in data for x in problems(data[k], sub, f"{path}.{k}")]
    if isinstance(data, list) and "items" in schema:
        return [x for i, v in enumerate(data) for x in problems(v, schema["items"], f"{path}[{i}]")]
    return []


def models_in_use() -> list[str]:
    """会用到的模型（操作电脑、闲聊、动手前重想、整理记忆各一个），去重，顺序不变。"""
    import config
    from mind import consolidate  # 放在函数里：consolidate 间接引用了这个模块
    return list(dict.fromkeys([config.MODEL, config.CHAT_MODEL, config.PLAN_MODEL, consolidate.MEMORY_MODEL]))


def _httpx():
    try:
        import httpx2 as hx
    except ImportError:
        import httpx as hx
    return hx


def _anthropic():
    """Anthropic 客户端，连接留久一点。SDK 默认闲 5 秒就把连接关掉，而两句话之间几乎总是超过 5 秒，
    于是每一轮都要重新建连接（实测首字 0.75 秒变成 1.6 秒）。留 10 分钟；再配合 Brain.warm 隔一阵碰一下，对面也不会先关。"""
    import anthropic
    try:
        hx = _httpx()
        return anthropic.Anthropic(http_client=anthropic.DefaultHttpxClient(
            limits=hx.Limits(max_connections=20, max_keepalive_connections=10, keepalive_expiry=600)))
    except Exception as e:  # SDK 换了底层库之类：退回默认的，只是慢一点
        print(f"(连接保活没配上，用默认的: {e})")
        return anthropic.Anthropic()


def make_client():
    """照 .env 建客户端；该填的没填就退出并说清楚填哪一个。"""
    if COMPAT:
        local = re.search(r"//(localhost|127\.0\.0\.1)[:/]", LLM_BASE + "/")
        if not os.environ.get(KEY_ENV) and not local:
            sys.exit(f"要用 {LLM or LLM_BASE} 但没有 {KEY_ENV}。打开 monika/assistant/.env，把那家的 key 填在 {KEY_ENV}= 后面。")
        from config import MODEL
        if not MODEL:
            sys.exit(f"{LLM or LLM_BASE} 没有默认模型。打开 monika/assistant/.env，把模型名填在 MONIKA_LLM_MODEL= 后面。")
        if LLM_PRESET.get("note"):
            print(f"⚠️ {LLM_PRESET['note']}")
        if blocked := [m for m in models_in_use() if not tools_ok(m)]:
            print(f"⚠️ {'、'.join(blocked)} 不能在这个接口里调工具：她只能聊天，操作电脑、记忆、提醒都用不了。"
                  "建议换成支持工具调用（function calling）的模型；确认它其实能调工具的话，在 .env 写 MONIKA_LLM_TOOLS=1。")
        from core import history  # 放在函数里：history 间接引用了这个模块
        if (win := window()) and win < history.SMALLEST:
            print(f"⚠️ 上下文窗口只有 {win} token：她的人设、记忆和工具定义就要约 {history.BASE_TOKENS}，几乎放不下对话，"
                  f"会频繁压缩、忘得很快。建议换窗口至少 {history.SMALLEST} 的模型（本地 ollama 调大 OLLAMA_CONTEXT_LENGTH，再改 .env 的 MONIKA_LLM_CONTEXT）。")
        return Compat(LLM_BASE, os.environ.get(KEY_ENV, ""))
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not key:
        sys.exit("没有 ANTHROPIC_API_KEY。打开 monika/assistant/.env，把 key 填在 ANTHROPIC_API_KEY= 后面。")
    if not key.startswith("sk-ant-"):
        print(f"⚠️ ANTHROPIC_API_KEY 开头是 {key[:7]!r}，官方 key 应该以 'sk-ant-' 开头，可能填错了。")
    return _anthropic()


# ---------- Anthropic 的写法 → OpenAI 的写法 ----------

def _g(b, k, default=None):
    """历史里的块有时是 dict（自己拼的），有时是对象（模型回答的）。"""
    return b.get(k, default) if isinstance(b, dict) else getattr(b, k, default)


def _text(content) -> str:
    """一段内容里的文字（字符串，或块列表里的 text 块）。"""
    if isinstance(content, str):
        return content
    return "\n\n".join(_g(b, "text") or "" for b in content or [] if _g(b, "type") == "text" and isinstance(_g(b, "text"), str))


def _image(b) -> dict:
    src = _g(b, "source") or {}
    return {"type": "image_url", "image_url": {"url": f"data:{_g(src, 'media_type', 'image/jpeg')};base64,{_g(src, 'data', '')}"}}


def _parts(blocks, vision: bool) -> list:
    """用户消息里的块：文字照搬，图片换成 image_url（看不了图的模型换成一句话）。"""
    out = []
    for b in blocks:
        kind = _g(b, "type")
        if kind == "text" and _g(b, "text"):
            out.append({"type": "text", "text": _g(b, "text")})
        elif kind == "image":
            out.append(_image(b) if vision else {"type": "text", "text": NO_IMAGE})
    return out


def _user(content, vision: bool) -> list:
    """一条 user 消息。工具结果在 OpenAI 那边是单独的 tool 消息、只能放文字：结果里的截图挪到紧跟着的一条 user 消息里。"""
    if isinstance(content, str):
        return [{"role": "user", "content": content}]
    out, rest = [], []
    for b in content:
        if _g(b, "type") != "tool_result":
            rest.append(b)
            continue
        inner = _g(b, "content")
        out.append({"role": "tool", "tool_call_id": _g(b, "tool_use_id"), "content": _text(inner) or "（完成）"})
        if not isinstance(inner, str):
            rest[:0] = [x for x in inner or [] if _g(x, "type") == "image"]
    if parts := _parts(rest, vision):
        out.append({"role": "user", "content": parts})
    return out


def _assistant(content) -> list:
    """一条 assistant 消息：文字合在一起，tool_use 变成 tool_calls；Anthropic 的思考、服务端搜索的块不带。
    当时对方返回的消息里有标准字段以外的东西（provider_raw 块）、而且工具调用没被改过：原样发回。"""
    if isinstance(content, str):
        return [{"role": "assistant", "content": content}] if content else []
    ids = [_g(b, "id") for b in content if _g(b, "type") == "tool_use"]
    raw = next((_g(b, "message") for b in content if _g(b, "type") == "provider_raw"), None)
    if raw and [c.get("id") for c in raw.get("tool_calls") or []] == ids:
        return [raw]
    calls = [{"id": _g(b, "id"), "type": "function",
              "function": {"name": _g(b, "name"), "arguments": json.dumps(_g(b, "input") or {}, ensure_ascii=False)}}
             for b in content if _g(b, "type") == "tool_use"]
    text = _text(content)
    if not text and not calls:
        return []
    msg = {"role": "assistant", "content": text}  # 没有文字也写成空串：有的家不收 null
    if calls:
        msg["tool_calls"] = calls
    return [msg]


def _merged(msgs: list) -> list:
    """挨着的两条 user 合成一条（有的家要求角色交替）；只有文字的内容合成一个字符串（有的家不收列表）。"""
    out = []
    for m in msgs:
        if m["role"] == "user" and out and out[-1]["role"] == "user":
            a, b = out[-1]["content"], m["content"]
            as_parts = lambda c: [{"type": "text", "text": c}] if isinstance(c, str) else c
            out[-1] = {"role": "user", "content": as_parts(a) + as_parts(b)}
        else:
            out.append(dict(m))
    for m in out:
        if m["role"] == "user" and isinstance(m["content"], list) and all(p["type"] == "text" for p in m["content"]):
            m["content"] = "\n\n".join(p["text"] for p in m["content"])
    return out


def to_messages(system, messages, vision: bool = True) -> list:
    out = [{"role": "system", "content": _text(system)}] if system else []
    for m in messages:
        out += _user(m["content"], vision) if m["role"] == "user" else _assistant(m["content"])
    return _merged(out)


def _clean(schema):
    """去掉这家不认的 JSON Schema 写法。properties 下面那一层的键是参数名，不是写法，不动。"""
    if isinstance(schema, list):
        return [_clean(x) for x in schema]
    if not isinstance(schema, dict):
        return schema
    return {k: ({name: _clean(v) for name, v in val.items()} if k == "properties" and isinstance(val, dict) else _clean(val))
            for k, val in schema.items() if k not in SCHEMA_DROP}


def to_tools(tools, clean: bool = False) -> list:
    """只带她自己的工具（有 input_schema 的）；Anthropic 服务端的工具（只有 type）别家没有。"""
    out = []
    for t in tools or []:
        if "input_schema" not in t:
            continue
        fn = {"name": t["name"], "description": t.get("description", ""), "parameters": t["input_schema"]}
        if clean:
            fn["parameters"] = _clean(fn["parameters"])
            if not fn["parameters"].get("properties"):  # 没有参数的工具：这家不收空的参数定义，整项不带
                del fn["parameters"]
        out.append({"type": "function", "function": fn})
    return out


def _thinks(kw: dict) -> bool:
    """这次调用是不是要认真想：调用方明说关思考、或把用心程度压到 low 的，不是。"""
    return (kw.get("thinking") or {}).get("type") != "disabled" and (kw.get("output_config") or {}).get("effort") != "low"


def to_request(kw: dict, stream: bool = False) -> dict:
    """messages.create(**kw) 的参数 → /chat/completions 的请求体。"""
    system = kw.get("system")
    body = {"model": kw["model"], MAX_KEY: kw["max_tokens"]}
    fmt = (kw.get("output_config") or {}).get("format")
    if fmt:  # json_schema 不是每家都有，json_object 都有：格式要求写进 system（DeepSeek 还要求提示里出现 JSON 这个词）
        system = _text(system) + "\n\n只输出一个 JSON 对象，不要别的文字。它要符合这个 JSON Schema：\n" + json.dumps(fmt.get("schema"), ensure_ascii=False)
        body["response_format"] = {"type": "json_object"}
    body["messages"] = to_messages(system, kw["messages"], sees(kw["model"]))
    if tools_ok(kw["model"]) and (tools := to_tools(kw.get("tools"), LLM_PRESET.get("clean_schema", False))):
        body["tools"] = tools
    if STYLE in THINK:
        body.update(THINK[STYLE](_thinks(kw)))
    if kw["model"].startswith(tuple(LLM_PRESET.get("auto_cache", ()))):  # 转到 Claude 时缓存要自己开：最外层带一个就是自动缓存
        body["cache_control"] = {"type": "ephemeral"}
    if stream:
        body["stream"], body["stream_options"] = True, {"include_usage": True}
    return body


# ---------- OpenAI 的回答 → Anthropic 的样子 ----------

def _usage(u: dict | None):
    """OpenAI 的 prompt_tokens 含缓存读到的那部分，Anthropic 的 input_tokens 不含：拆开，花费才算得对。"""
    u = u or {}
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or u.get("prompt_cache_hit_tokens") or u.get("cached_tokens") or 0
    out = NS(input_tokens=max((u.get("prompt_tokens") or 0) - cached, 0), output_tokens=u.get("completion_tokens") or 0,
             cache_read_input_tokens=cached, cache_creation_input_tokens=0)
    paid = u.get(LLM_PRESET.get("cost_key", ""))
    if isinstance(paid, (int, float)) and not isinstance(paid, bool):  # 这家直接告诉了实际花费：花费用它，不按价格表估
        out.cost = float(paid)
    return out


def _http_error(status: int, text: str) -> str:
    """出错信息；预设表里有这家这种错的人话，接在原文后面。"""
    hint = next((h for key, h in LLM_PRESET.get("errors", {}).items() if key in text), "")
    return f"{status} {text[:300]}" + (f"\n{hint}" if hint else "")


def _unfence(text: str) -> str:
    """要 JSON 时有的模型还是包一层 ```json … ```：剥掉。"""
    m = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", text, re.S)
    return m.group(1) if m else text


def _said(content) -> str:
    """回答里的文字。多数家是字符串；开了思考的 Mistral 是块列表（思考块 + 文字块）。"""
    if isinstance(content, list):
        return "".join(p.get("text") or "" for p in content if isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str))
    return content or ""


def _message(raw: dict, finish: str | None, usage: dict | None, as_json: bool = False):
    """对方返回的 assistant 消息 → Anthropic 响应的样子。raw 会被整理（补上空的调用编号、去掉空字段），需要时原样存起来。"""
    text, calls = _said(raw.get("content")), [c for c in raw.get("tool_calls") or [] if isinstance(c, dict)]
    blocks = [NS(type="text", text=_unfence(text) if as_json else text)] if text else []
    for i, c in enumerate(calls):
        fn = c.setdefault("function", {})
        c["id"] = c.get("id") or f"call_{i}"  # 有的家给空的编号，回传时会被拒
        c.setdefault("type", "function")
        args = fn.get("arguments")
        if isinstance(args, dict):  # 有的家给的不是字符串
            fn["arguments"] = json.dumps(args, ensure_ascii=False)
        else:
            try:
                args = json.loads(args or "{}")  # 没有参数的工具常给空串
            except ValueError:
                args = {}  # 参数不是合法 JSON：按没给参数算，工具自己会说缺什么
            if not isinstance(fn.get("arguments"), str) or not fn.get("arguments"):
                fn["arguments"] = "{}"
        blocks.append(NS(type="tool_use", id=c["id"], name=fn.get("name") or "", input=args if isinstance(args, dict) else {}))
    extra = any(v for k, v in raw.items() if k not in PLAIN) or any(k not in CALL_PLAIN for c in calls for k in c) or isinstance(raw.get("content"), list)
    if extra:  # 推理内容、思考签名之类：整条留着，下次原样发回（_assistant）
        keep = {k: v for k, v in raw.items() if v not in (None, [], "") or k == "content"}
        blocks.append(NS(type="provider_raw", message={**keep, "role": "assistant", "content": keep.get("content") or ""}))
    stop = "tool_use" if calls else STOP.get(finish or "stop", "end_turn")  # 有的家调了工具却说 stop：以真调了没有为准
    return NS(content=blocks, stop_reason=stop, usage=_usage(usage))


def _fail(data) -> None:
    """有的家（OpenRouter）生成到一半出错也回 200，错误写在响应体里。"""
    if isinstance(data, dict) and data.get("error") and not data.get("choices"):
        raise RuntimeError(str(data["error"])[:300])


def from_response(data: dict, as_json: bool = False):
    _fail(data)
    choice = (data.get("choices") or [{}])[0]
    return _message(dict(choice.get("message") or {}), choice.get("finish_reason"), data.get("usage"), as_json)


def _retrying(send, sleep=time.sleep):
    """send() 发一次请求、返回带 status_code 的响应。该重试的状态码和连接错误重试几次，等多久看 retry-after，没有就 0.5、1 秒。
    返回最后一次的响应；一直连不上就把最后的错误抛出去。"""
    for n in range(RETRIES + 1):
        try:
            r = send()
        except Exception as e:
            if n == RETRIES or type(e).__name__ not in ("ConnectError", "ConnectTimeout", "ReadError", "RemoteProtocolError", "PoolTimeout"):
                raise
            sleep(0.5 * 2 ** n)
            continue
        if r.status_code not in RETRY_ON or n == RETRIES:
            return r
        try:
            wait = float(r.headers.get("retry-after", ""))
        except ValueError:
            wait = 0.5 * 2 ** n
        r.close()
        sleep(min(max(wait, 0), RETRY_WAIT))


class _Stream:
    """和 SDK 的 messages.stream 用法一样：with … as st: for ev in st: …；st.get_final_message()。
    只往外给文字增量（content_block_delta / text_delta）；工具调用和别的字段攒到最后一起给。"""

    def __init__(self, http, url: str, body: dict, timeout):
        self._open = lambda: http.send(http.build_request("POST", url, json=body, timeout=timeout), stream=True)
        self.raw, self.calls, self.finish, self.usage = {"role": "assistant", "content": ""}, [], None, None

    def __enter__(self):
        self.resp = _retrying(self._open)  # 只在还没开始出字时重试；出到一半断了不重来
        if self.resp.status_code >= 400:
            detail = self.resp.read().decode("utf-8", "replace")[:300]
            self.resp.close()
            raise RuntimeError(_http_error(self.resp.status_code, detail))
        return self

    def __exit__(self, *exc):
        self.resp.close()

    def _call(self, c: dict) -> dict:
        """这一片属于哪个工具调用。标准是按 index；有的家不给 index：带着新编号的是新的一个，否则接在上一个后面。"""
        i = c.get("index")
        if i is None:
            known = next((n for n, got in enumerate(self.calls) if c.get("id") and got.get("id") == c["id"]), None)
            i = known if known is not None else len(self.calls) if c.get("id") or not self.calls else len(self.calls) - 1
        while len(self.calls) <= i:
            self.calls.append({"id": None, "type": "function", "function": {"name": "", "arguments": ""}})
        return self.calls[i]

    def _take(self, delta: dict) -> str:
        """收下一片，返回这一片里要往外说的文字。"""
        for c in delta.get("tool_calls") or []:
            got, fn = self._call(c), c.get("function") or {}
            got["id"] = c.get("id") or got["id"]
            got["function"]["name"] += fn.get("name") or ""
            args = fn.get("arguments")
            got["function"]["arguments"] += args if isinstance(args, str) else json.dumps(args, ensure_ascii=False) if args else ""
            got.update({k: v for k, v in c.items() if k not in CALL_PLAIN and v})
        for k, v in delta.items():  # 标准字段以外的（推理内容等）：字符串接起来，列表接起来，别的照收
            if k in ("role", "content", "tool_calls") or v in (None, "", []):
                continue
            old = self.raw.get(k)
            self.raw[k] = old + v if isinstance(v, (str, list)) and isinstance(old, type(v)) else v
        piece = _said(delta.get("content"))
        if isinstance(delta.get("content"), list):  # 块列表（Mistral 开思考时）：整块留着，最后原样带回
            self.raw["content"] = (self.raw["content"] if isinstance(self.raw["content"], list) else []) + delta["content"]
        elif isinstance(self.raw["content"], str):
            self.raw["content"] += piece
        return piece

    def __iter__(self):
        for line in self.resp.iter_lines():
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":  # 冒号开头的是保活注释行
                continue
            try:
                chunk = json.loads(line[5:])
            except ValueError:
                continue
            _fail(chunk)
            self.usage = chunk.get("usage") or self.usage
            for choice in chunk.get("choices") or []:
                self.finish = choice.get("finish_reason") or self.finish
                if piece := self._take(choice.get("delta") or {}):
                    yield NS(type="content_block_delta", delta=NS(type="text_delta", text=piece))

    def get_final_message(self):
        return _message({**self.raw, "tool_calls": self.calls}, self.finish, self.usage)


class Compat:
    """OpenAI 兼容接口的客户端，对外和 anthropic.Anthropic 用到的那几样一样：messages.create / messages.stream / models.list。"""

    def __init__(self, base: str, key: str, transport=None):
        hx = _httpx()
        self.base = base.rstrip("/")
        self.http = hx.Client(
            headers={"Authorization": f"Bearer {key}"} if key else {}, transport=transport,
            timeout=hx.Timeout(600, connect=10),
            limits=hx.Limits(max_connections=20, max_keepalive_connections=10, keepalive_expiry=600))

    @property
    def messages(self):
        return self

    @property
    def models(self):
        return NS(list=lambda **_: self.http.get(f"{self.base}/models", timeout=10))

    def create(self, **kw):
        extra = {"timeout": kw["timeout"]} if kw.get("timeout") else {}
        r = _retrying(lambda: self.http.post(f"{self.base}/chat/completions", json=to_request(kw), **extra))
        if r.status_code >= 400:
            raise RuntimeError(_http_error(r.status_code, r.text))
        return from_response(r.json(), as_json=bool((kw.get("output_config") or {}).get("format")))

    def stream(self, **kw):
        return _Stream(self.http, f"{self.base}/chat/completions", to_request(kw, stream=True), kw.get("timeout") or self.http.timeout)
