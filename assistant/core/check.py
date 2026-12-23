"""自检：照 .env 建好客户端，对会用到的每个模型试几样她要用的本事，用人话说结果，并告诉你这对她意味着什么。
用法：`.venv/bin/python -m core.check`（或 `./monika.sh check`）。**会发真实请求**（每个模型约 5 次，都很短、很便宜），不记进她的账本。

试的五样：连接（能不能说话）、调工具、看图、按格式出 JSON、流式。前三样里连接、调工具、JSON 是必需的：
没过退出码是 1。看图和流式不过只影响一部分功能。预设表或 .env 已经声明做不到的（看不了图、不能调工具）不发请求，标「（预设）」。
核心逻辑是 `run(client, models, out)`，返回每一项的结果，测试用假 client 调它；`main()` 只负责建 client。
"""
import base64
import json
import os
import struct
import sys
import zlib

from core import budget, llm

NEEDED = ("连接", "调工具", "JSON")  # 必需的几项
PING = {"name": "ping", "description": "测试用的空工具，不做任何事。", "input_schema": {
    "type": "object", "properties": {"word": {"type": "string", "description": "随便一个词"}}, "required": ["word"]}}
SCHEMA = {"type": "object", "properties": {"color": {"type": "string"}, "number": {"type": "integer"}}, "required": ["color", "number"]}
RED = ("红", "red")
MAX_TOKENS = 512  # 思考型模型会先想一会儿，给少了会把 token 全花在思考上、一个字也没有


def red_png(size: int = 32) -> str:
    """一张纯红的小 PNG（标准库自己拼），返回 base64。"""
    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))
    rows = b"".join(b"\x00" + b"\xff\x00\x00" * size for _ in range(size))
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
    return base64.b64encode(png).decode()


def why(e: Exception) -> str:
    """出错原文 + 最可能的原因。"""
    raw = f"{type(e).__name__}: {e}"
    low = raw.lower()
    if any(k in low for k in ("401", "unauthorized", "authentication", "invalid api key", "incorrect api key")):
        tip = "key 不对或没填对（401）：检查 .env 里的 key，注意别带空格和引号"
    elif any(k in low for k in ("402", "insufficient", "balance", "quota", "billing", "余额", "credit")):
        tip = "余额不足或额度用完：去那家的控制台充值/看额度"
    elif any(k in low for k in ("404", "not found", "does not exist", "model_not_found", "no such model")):
        tip = "模型名不对（404）：检查 MONIKA_LLM_MODEL / VA_MODEL / MONIKA_CHAT_MODEL 等的拼写"
    elif any(k in low for k in ("connect", "timed out", "timeout", "resolve", "refused", "network", "unreachable")):
        tip = "连不上：检查网络、代理，和 MONIKA_LLM_BASE_URL 的地址（本地 Ollama 要先启动）"
    elif "429" in low or "rate" in low:
        tip = "被限流了：过一会儿再试"
    else:
        tip = "原因不明：对照上面的出错原文看"
    return f"{raw[:400]}\n      最可能：{tip}"


def _text(resp) -> str:
    return "".join(getattr(b, "text", "") or "" for b in getattr(resp, "content", []) or [] if getattr(b, "type", "") == "text")


def _one(model: str, item: str, test) -> dict:
    """跑一项，出错记下原因，不影响后面的。test 返回 (通过没有, 说明)。"""
    try:
        passed, detail = test()
    except Exception as e:  # 单项失败不能拖垮别的项
        return {"model": model, "item": item, "ok": False, "detail": why(e)}
    return {"model": model, "item": item, "ok": passed, "detail": detail}


def _skip(model: str, item: str, detail: str) -> dict:
    return {"model": model, "item": item, "ok": None, "detail": detail}


def _t_connect(client, model):
    resp = client.messages.create(model=model, max_tokens=MAX_TOKENS, messages=[{"role": "user", "content": "只回答一个词：好"}])
    text = _text(resp).strip()
    return bool(text), f"回答：{text[:30]}" if text else f"回答是空的（stop_reason={getattr(resp, 'stop_reason', '?')}）"


def _t_tools(client, model):
    resp = client.messages.create(model=model, max_tokens=MAX_TOKENS, tools=[PING], messages=[
        {"role": "user", "content": "请调用 ping 工具，word 填 hi。不要回答别的。"}])
    got = [b for b in resp.content if getattr(b, "type", "") == "tool_use"]
    return bool(got), f"调用了 {got[0].name}({json.dumps(got[0].input, ensure_ascii=False)})" if got else f"没有调工具，回的是：{_text(resp)[:40]}"


def _t_vision(client, model):
    img = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": red_png()}}
    resp = client.messages.create(model=model, max_tokens=MAX_TOKENS, messages=[
        {"role": "user", "content": [img, {"type": "text", "text": "这张图是什么颜色？只回答一个颜色词。"}]}])
    text = _text(resp).strip()
    return any(k in text.lower() for k in RED), f"回答：{text[:30]}（应该是红色）"


def _t_json(client, model):
    resp = client.messages.create(model=model, max_tokens=MAX_TOKENS, output_config={"format": {"type": "json_schema", "schema": SCHEMA}},
                                  messages=[{"role": "user", "content": "给一个颜色名和一个整数。"}])
    text = _text(resp).strip()
    data = json.loads(text)
    missing = [k for k in SCHEMA["required"] if not isinstance(data, dict) or k not in data]
    return not missing, f"解析成功：{text[:60]}" if not missing else f"能解析但缺字段 {missing}：{text[:60]}"


def _t_stream(client, model):
    pieces = 0
    with client.messages.stream(model=model, max_tokens=MAX_TOKENS, messages=[{"role": "user", "content": "只回答一个词：好"}]) as st:
        for ev in st:
            pieces += getattr(ev, "type", "") == "content_block_delta" and getattr(getattr(ev, "delta", None), "type", "") == "text_delta"
        final = st.get_final_message()
    u = getattr(final, "usage", None)
    used = (getattr(u, "input_tokens", 0) or 0) + (getattr(u, "output_tokens", 0) or 0) + (getattr(u, "cache_read_input_tokens", 0) or 0)
    return bool(pieces and used), f"{pieces} 段文字增量，用量 {getattr(u, 'input_tokens', '?')} 入 / {getattr(u, 'output_tokens', '?')} 出"


def declared(model: str) -> dict:
    """预设表或 .env 已经声明做不到的事 → 说明文字。"""
    src = lambda name: "（.env）" if os.environ.get(name) in ("0", "1") else "（预设）"
    out = {}
    if not llm.tools_ok(model):
        out["调工具"] = f"不能调工具{src('MONIKA_LLM_TOOLS')}"
    if not llm.sees(model):
        out["看图"] = f"看不了图{src('MONIKA_LLM_VISION')}"
    return out


def check_model(client, model: str, out=print) -> list[dict]:
    """一个模型的五项。连接没过，后面几项不试。"""
    no = declared(model)
    first = _one(model, "连接", lambda: _t_connect(client, model))
    items = [first]
    plan = [("调工具", _t_tools), ("看图", _t_vision), ("JSON", _t_json), ("流式", _t_stream)]
    for item, test in plan:
        if not first["ok"]:
            items.append(_skip(model, item, "没试（连接没过）"))
        elif item in no:
            items.append(_skip(model, item, no[item]))
        else:
            items.append(_one(model, item, lambda t=test: t(client, model)))
    out(f"\n模型 {model}")
    for r in items:
        mark = {True: "✅", False: "❌", None: "➖"}[r["ok"]]
        out(f"  {mark} {r['item']}：{r['detail']}")
    return items


def run(client, models: list[str], out=print) -> list[dict]:
    """对每个模型依次试，打印每一项，最后打印「对她的影响」。返回全部结果。"""
    results = []
    for model in models:
        results += check_model(client, model, out)
    summary(results, out)
    return results


def passed(results: list[dict]) -> bool:
    """必需的几项（连接、调工具、JSON）是不是都过了。"""
    return all(r["ok"] is True for r in results if r["item"] in NEEDED) and bool(results)


EFFECT = {
    "调工具": "不能调工具 → 她只能聊天：不能操作电脑、记不了记忆、设不了提醒和定时任务、查不了网页",
    "看图": "不能看图 → 她看不了屏幕，也看不了你发的图片",
    "JSON": "不能按格式出 JSON → 整理记忆（日记、长期记忆）会失败，她会一直记不住事",
    "流式": "流式不正常 → 说话要等整句出来才显示和朗读，会慢，也可能出错",
}


def summary(results: list[dict], out=print) -> None:
    out("\n—— 总结 ——")
    bad = False
    for model in dict.fromkeys(r["model"] for r in results):
        mine = {r["item"]: r for r in results if r["model"] == model}
        if mine["连接"]["ok"] is not True:
            out(f"❌ {model}：连不上或不能说话，别的没法测。先看上面的出错原因。")
            bad = True
            continue
        lacks = [EFFECT[i] for i in ("调工具", "看图", "JSON", "流式") if mine[i]["ok"] is not True]
        for line in lacks:
            out(f"⚠️ {model}：{line}")
        bad = bad or bool(lacks)
    out("✅ 全部通过，可以用了。" if not bad else "上面有 ⚠️/❌ 的，对应的功能会受影响；连接、调工具、JSON 是必需的，没过的话她基本不能正常用。")


def where_price(model: str) -> str:
    """这个模型的价格从哪来（顺序和 budget.cost 一样）。"""
    if model in budget.PRICES:
        return "内置价目表（Claude）"
    if llm.PRICE:
        return ".env 的 MONIKA_LLM_PRICE"
    if llm.price(model):
        return "预设表（会过时，对一下那家的官方价）"
    return f"没有：按最贵的算（{budget.FALLBACK[0]}/{budget.FALLBACK[1]} 美元每百万 token），每日额度会很快用完。请在 .env 填 MONIKA_LLM_PRICE=输入,输出[,缓存读]"


def describe(out=print) -> None:
    """用的是哪家、每个分工用哪个模型、价格从哪来。"""
    import config
    from mind import consolidate
    out(f"用的是：{config.LLM or ('自己填的地址 ' + config.LLM_BASE if config.COMPAT else 'Claude（Anthropic 官方）')}"
        + (f"，地址 {config.LLM_BASE}" if config.COMPAT and config.LLM else ""))
    roles = [("操作电脑的步骤（VA_MODEL）", config.MODEL), ("闲聊和主动开口（MONIKA_CHAT_MODEL）", config.CHAT_MODEL),
             ("动手前重想（MONIKA_PLAN_MODEL）", config.PLAN_MODEL), ("整理记忆（MONIKA_MEMORY_MODEL）", consolidate.MEMORY_MODEL)]
    for name, model in roles:
        out(f"  {name}：{model}")
    for model in dict.fromkeys(m for _, m in roles):
        out(f"  价格 {model}：{where_price(model)}")


def main() -> None:
    client = llm.make_client()
    describe()
    print("\n开始试（每个模型约 5 次很短的请求）…")
    sys.exit(0 if passed(run(client, llm.models_in_use())) else 1)


if __name__ == "__main__":
    main()
