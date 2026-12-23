"""离线测试第 1 部分之后：别家的模型（OpenAI 兼容接口，core/llm.py）。假的 HTTP 传输，不连网。
由 dev/offline_test.py 在同一个命名空间里执行，不单独跑。"""
# flake8: noqa
from core import llm as LM
_hx = LM._httpx()

_shot = {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "QUJD"}}
_kw = dict(model="deepseek-chat", max_tokens=100, cache_control={"type": "ephemeral"}, output_config={"effort": "low"},
           system=[{"type": "text", "text": "人设", "cache_control": {"type": "ephemeral"}}, {"type": "text", "text": "记忆"}],
           tools=[B.TOOLS[0], B.WEB_SEARCH_TOOL],
           messages=[{"role": "user", "content": "看看屏幕"},
                     {"role": "assistant", "content": [NS(type="thinking", thinking="想", signature="s"), text("我看看"),
                                                       call("c1", "look_screen", {"window": "终端"})]},
                     {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": [_shot, {"type": "text", "text": "截好了"}]},
                                                  {"type": "text", "text": "〔程序核对〕", "cache_control": {"type": "ephemeral"}}]},
                     {"role": "assistant", "content": "看到了"}])
_body = LM.to_request(_kw)
_m = _body["messages"]
results.append(ok(_m[0] == {"role": "system", "content": "人设\n\n记忆"} and "cache_control" not in json.dumps(_body)
                  and "output_config" not in _body and _body["max_tokens"] == 100, "别家模型：system 合成一段，缓存标记和用心程度不带"))
results.append(ok([t["function"]["name"] for t in _body["tools"]] == [B.TOOLS[0]["name"]]
                  and _body["tools"][0]["function"]["parameters"] == B.TOOLS[0]["input_schema"], "别家模型：只带她自己的工具，Anthropic 的联网搜索不带"))
results.append(ok(_m[2]["content"] == "我看看" and _m[2]["tool_calls"][0]["id"] == "c1"
                  and json.loads(_m[2]["tool_calls"][0]["function"]["arguments"]) == {"window": "终端"}, "别家模型：tool_use 变成 tool_calls，思考块不带"))
results.append(ok(_m[3] == {"role": "tool", "tool_call_id": "c1", "content": "截好了"} and _m[4]["role"] == "user"
                  and _m[4]["content"][0]["image_url"]["url"] == "data:image/jpeg;base64,QUJD" and _m[4]["content"][1]["text"] == "〔程序核对〕"
                  and _m[5] == {"role": "assistant", "content": "看到了"}, "别家模型：工具结果是单独的 tool 消息，截图挪到紧跟的 user 消息里"))
os.environ["MONIKA_LLM_VISION"] = "0"
results.append(ok(LM.to_request(_kw)["messages"][4]["content"] == LM.NO_IMAGE + "\n\n〔程序核对〕", "别家模型：看不了图的模型，图片换成一句话"))
del os.environ["MONIKA_LLM_VISION"]
_r = LM.from_response({"choices": [{"finish_reason": "tool_calls", "message": {"content": "好", "tool_calls": [
    {"id": "x1", "type": "function", "function": {"name": "click", "arguments": '{"x": 3}'}},
    {"id": "x2", "type": "function", "function": {"name": "click", "arguments": "{坏的"}}]}}],
    "usage": {"prompt_tokens": 1000, "completion_tokens": 20, "prompt_tokens_details": {"cached_tokens": 800}}})
results.append(ok([b.type for b in _r.content] == ["text", "tool_use", "tool_use"] and _r.content[1].input == {"x": 3} and _r.content[2].input == {}
                  and _r.stop_reason == "tool_use", "别家模型：回答变回 text / tool_use 块，参数不是合法 JSON 按没给算"))
results.append(ok((_r.usage.input_tokens, _r.usage.cache_read_input_tokens, _r.usage.output_tokens) == (200, 800, 20),
                  "别家模型：缓存读到的量从输入里拆出来"))
results.append(ok(LM.from_response({"choices": [{"finish_reason": "content_filter", "message": {"content": ""}}]}).stop_reason == "refusal"
                  and LM.from_response({"choices": [{"finish_reason": "length", "message": {"content": "半"}}]}).stop_reason == "max_tokens",
                  "别家模型：被拦、被截断对应到 refusal / max_tokens"))
_old_price = LM.PRICE
LM.PRICE = (1.0, 2.0, 0.5)
results.append(ok(abs(BG.cost(_r.usage, "deepseek-chat") - (200 * 1.0 + 20 * 2.0 + 800 * 0.5) / 1e6) < 1e-12
                  and abs(BG.cost(NS(input_tokens=1e5, output_tokens=0), "claude-haiku-5-5") - BG.PRICES["claude-haiku-5-5"][0] / 10) < 1e-9, "别家模型：花费按 .env 里填的价算，Claude 的照价目表"))
LM.PRICE = None
results.append(ok(BG.cost(NS(input_tokens=1e6, output_tokens=0), "deepseek-chat") == BG.FALLBACK[0], "别家模型：没填价按最贵的算"))
LM.PRICE = _old_price

# 整轮：假的 /chat/completions（流式），她调一次工具再回答
_sent = []
def _sse(*chunks): return ("".join("data: " + json.dumps(c, ensure_ascii=False) + "\n\n" for c in chunks) + "data: [DONE]\n\n").encode()
_script = [
    _sse({"choices": [{"delta": {"role": "assistant", "content": "好，"}}]}, {"choices": [{"delta": {"content": "我来设"}}]},
         {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "t9", "function": {"name": "schedule_task", "arguments": '{"what": "提醒喝茶", '}}]}}]},
         {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"kind": "daily", "time": "15:00"}'}}]}, "finish_reason": "tool_calls"}]},
         {"choices": [], "usage": {"prompt_tokens": 50, "completion_tokens": 9}}),
    _sse({"choices": [{"delta": {"content": "设好啦"}, "finish_reason": "stop"}]}, {"choices": [], "usage": {"prompt_tokens": 60, "completion_tokens": 3}}),
]
def _serve(req):
    if req.url.path.endswith("/models"):
        return _hx.Response(200, json={"data": []})
    if "json_object" in req.content.decode():
        return _hx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": '```json\n{"a": 1}\n```'}}], "usage": {}})
    _sent.append(json.loads(req.content))
    return _hx.Response(200, content=_script.pop(0)) if _script else _hx.Response(500, text="余额不足")
_cc = LM.Compat("http://fake.test/v1", "k", transport=_hx.MockTransport(_serve))
_heard = []
_lb = B.Brain(emit=lambda kind, **d: _heard.append(d.get("text", "")) if kind == "delta" else None, client=_cc)
_ans = _lb.ask("每天下午三点提醒我喝茶")
results.append(ok("".join(_heard) == "好，我来设设好啦" and _ans == "设好啦" and "每天 15:00：提醒喝茶" in TK.listing(), "别家模型：整轮跑通（流式出字、调工具、再回答）"))
results.append(ok(len(_sent) == 2 and _sent[0]["stream"] is True and _sent[1]["messages"][-1]["role"] == "tool"
                  and _sent[1]["messages"][-1]["tool_call_id"] == "t9" and _sent[1]["messages"][-2]["tool_calls"][0]["id"] == "t9"
                  and _lb.cost_in == 110, "别家模型：第二次请求带着工具调用和结果，用量记上了"))
_j = _cc.create(model="m", max_tokens=10, system="整理", messages=[{"role": "user", "content": "x"}], output_config={"format": {"type": "json_schema", "schema": {"type": "object"}}})
results.append(ok(json.loads(_j.content[0].text) == {"a": 1}, "别家模型：要 JSON 时用 json_object，包着的代码围栏剥掉"))
_n = len(_lb.messages)
results.append(ok("500" in _lb.ask("再说一句") and len(_lb.messages) == _n and "余额不足" in _lb.last_error, "别家模型：接口报错整轮回滚，原因留着"))
# ---- 各家不一样的地方（预设表）和"兼容"接口的出入
from core import providers as PV
_who = lambda name: (setattr(LM, "LLM", name), setattr(LM, "LLM_PRESET", PV.PRESETS.get(name, {})), setattr(LM, "STYLE", PV.PRESETS.get(name, {}).get("think", "")))
_keep = (LM.LLM, LM.LLM_PRESET, LM.STYLE)
_chat, _plan = {**_kw, "output_config": {"effort": "low"}}, {k: v for k, v in _kw.items() if k != "output_config"}
_who("deepseek")
results.append(ok(LM.to_request(_chat)["thinking"] == {"type": "disabled"} and LM.to_request(_plan)["thinking"] == {"type": "enabled"}
                  and LM.to_request({**_plan, "thinking": {"type": "disabled"}})["thinking"] == {"type": "disabled"},
                  "DeepSeek：闲聊和调用方关了思考的不想，动手前重想那次才想"))
results.append(ok(LM.to_request({**_kw, "model": "deepseek-v4-pro"})["messages"][4]["content"].startswith(LM.NO_IMAGE)
                  and isinstance(LM.to_request({**_kw, "model": "deepseek-flash"})["messages"][4]["content"], list)
                  and LM.price("deepseek-flash") == (0.30, 1.20, 0.006) and LM.price("没听过的") is None, "DeepSeek：专业版看不了图换成一句话，价格照预设表"))
_who("openai")
results.append(ok(LM.to_request(_chat)["reasoning_effort"] == "none" and LM.to_request(_plan)["reasoning_effort"] == "none", "OpenAI：这个接口里调工具时思考只能是 none"))
_who("gemini")
_tools = [{"name": "a", "description": "", "input_schema": {"type": "object", "properties": {}}},
          {"name": "b", "description": "", "input_schema": {"type": "object", "additionalProperties": False, "$schema": "x",
                                                            "properties": {"not": {"type": "string"}, "n": {"type": "array", "items": {"type": "object", "additionalProperties": False}}}}}]
_gt = LM.to_request({**_chat, "tools": _tools})
results.append(ok("parameters" not in _gt["tools"][0]["function"] and set(_gt["tools"][1]["function"]["parameters"]["properties"]) == {"not", "n"}
                  and "additionalProperties" not in json.dumps(_gt) and "$schema" not in json.dumps(_gt)
                  and _gt["reasoning_effort"] == "low" and "reasoning_effort" not in LM.to_request(_plan),
                  "Gemini：工具参数里它不认的写法去掉（叫这个名字的参数不动），没参数的整项不带；思考关不掉只调浅"))
_who("openrouter")
results.append(ok(LM.to_request({**_chat, "model": "anthropic/claude-sonnet-5.5"}).get("cache_control") == {"type": "ephemeral"}
                  and "cache_control" not in LM.to_request({**_chat, "model": "x/y"}) and LM.to_request(_chat)["reasoning"] == {"effort": "low"},
                  "OpenRouter：转到 Claude 时在最外层开缓存，别的模型不带"))
_who("")
results.append(ok(not {"thinking", "reasoning_effort", "reasoning"} & set(LM.to_request(_plan)), "不认识的家：不传任何思考参数"))
LM.LLM, LM.LLM_PRESET, LM.STYLE = _keep
results.append(ok(PV.pick("", "https://openrouter.ai/api/v1")[0] == "openrouter" and PV.pick("", "https://api.moonshot.cn/v1") == ("", {}) and PV.pick("DeepSeek", "")[1]["base"] == "https://api.deepseek.com"
                  and PV.pick("", "http://192.168.1.2:8000/v1") == ("", {})
                  and all(p.get("think", "low") in LM.THINK for p in PV.PRESETS.values()), "预设：按名字或地址认出是哪家，认不出就是最普通的写法"))

# 推理内容 / 思考签名：标准字段以外有东西的，整条原样存、原样带回
_ds = LM.from_response({"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "好", "reasoning_content": "我想想",
    "tool_calls": [{"id": "", "type": "function", "function": {"name": "click", "arguments": ""}, "extra_content": {"google": {"thought_signature": "SIG"}}}]}}]})
_back = LM.to_messages(None, [{"role": "assistant", "content": _ds.content}])
results.append(ok(_ds.stop_reason == "tool_use" and _ds.content[1].id == "call_0" and _ds.content[1].input == {}
                  and _back[0]["reasoning_content"] == "我想想" and _back[0]["tool_calls"][0]["extra_content"]["google"]["thought_signature"] == "SIG"
                  and _back[0]["tool_calls"][0]["id"] == "call_0" and _back[0]["tool_calls"][0]["function"]["arguments"] == "{}",
                  "回传：推理内容和思考签名跟着那条消息原样带回；空的调用编号和空参数补上；调了工具却说 stop 也按调了算"))
_dumped = [dict(vars(b)) for b in _ds.content]  # 大脑发出去前会把块转成 dict
results.append(ok(LM.to_messages(None, [{"role": "assistant", "content": _dumped}])[0].get("reasoning_content") == "我想想"
                  and "reasoning_content" not in LM.to_messages(None, [{"role": "assistant", "content": _dumped[:1] + _dumped[2:]}])[0],
                  "回传：工具调用被历史整理改过的，不再原样带回（免得和后面的结果对不上）"))
_pl = LM.from_response({"choices": [{"message": {"content": "嗯", "tool_calls": []}}]})
results.append(ok([b.type for b in _pl.content] == ["text"], "回传：没有多余字段的普通回答不另存一份"))
_ms = LM.from_response({"choices": [{"message": {"content": [{"type": "thinking", "thinking": [{"type": "text", "text": "想"}]}, {"type": "text", "text": "说"}]}}]})
results.append(ok(_ms.content[0].text == "说" and isinstance(LM.to_messages(None, [{"role": "assistant", "content": _ms.content}])[0]["content"], list),
                  "回传：回答是块列表的（Mistral 开思考），只取文字说出来，原样带回"))
_mm = LM.to_messages("s", [{"role": "user", "content": "一"}, {"role": "assistant", "content": []}, {"role": "user", "content": "二"},
                           {"role": "assistant", "content": [call("z", "click", {})]}])
results.append(ok([m["role"] for m in _mm] == ["system", "user", "assistant"] and _mm[1]["content"] == "一\n\n二" and _mm[2]["content"] == "",
                  "兜底：挨着的两条 user 合成一条；只有工具调用的回答 content 写空串不写 null"))
try:
    LM.from_response({"error": {"code": 502, "message": "上游挂了"}}); _e = ""
except RuntimeError as e:
    _e = str(e)
results.append(ok("上游挂了" in _e, "兜底：回 200 但响应体里是错误，照出错处理"))

# 流式：不给 index 的分片、推理内容、最后一片带用量；先 429 再成功
_n = {"calls": 0, "slept": []}
def _serve2(req):
    _n["calls"] += 1
    if _n["calls"] == 1:
        return _hx.Response(429, headers={"retry-after": "3"}, text="慢点")
    return _hx.Response(200, content=b": keep-alive\n\n" + _sse(
        {"choices": [{"delta": {"reasoning_content": "先"}}]}, {"choices": [{"delta": {"reasoning_content": "想", "content": "好"}}]},
        {"choices": [{"delta": {"tool_calls": [{"id": "a1", "function": {"name": "click", "arguments": '{"x":'}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"function": {"arguments": " 1}"}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"id": "a2", "function": {"name": "scroll", "arguments": {"dy": 2}}}]}}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 4, "prompt_cache_hit_tokens": 6}}))
_c2 = LM.Compat("http://fake.test/v1", "k", transport=_hx.MockTransport(_serve2))
_real_sleep, LM.time = LM.time, NS(sleep=lambda s: _n["slept"].append(s))
_retry_default = LM._retrying.__defaults__
LM._retrying.__defaults__ = (lambda s: _n["slept"].append(s),)
with _c2.stream(model="m", max_tokens=10, messages=[{"role": "user", "content": "x"}]) as _st:
    _pieces = [ev.delta.text for ev in _st]
    _fm = _st.get_final_message()
LM._retrying.__defaults__, LM.time = _retry_default, _real_sleep
results.append(ok(_n["calls"] == 2 and _n["slept"] == [3.0], "重试：被限流照 retry-after 等了再试"))
results.append(ok(_pieces == ["好"] and [(b.name, b.input) for b in _fm.content if b.type == "tool_use"] == [("click", {"x": 1}), ("scroll", {"dy": 2})]
                  and _fm.content[-1].message["reasoning_content"] == "先想" and _fm.usage.cache_read_input_tokens == 6 and _fm.usage.input_tokens == 4,
                  "流式：分片不带 index 也拼得对，参数不是字符串也收，推理内容攒着，最后一片的用量读得到"))
# ---- OpenRouter / Ollama 的针对性处理（照预设表）
_who("openrouter")
results.append(ok(LM.to_request({**_chat, "model": "~anthropic/claude-sonnet-latest"}).get("cache_control") == {"type": "ephemeral"}
                  and "cache_control" not in LM.to_request({**_chat, "model": "openai/gpt-x"}), "OpenRouter：带 ~ 的 Claude 别名也开缓存，认的前缀写在预设表里"))
_orr = LM.from_response({"choices": [{"message": {"content": "好"}}], "usage": {"prompt_tokens": 100, "completion_tokens": 10, "cost": 0.0123}})
_orz = LM.from_response({"choices": [{"message": {"content": "好"}}], "usage": {"prompt_tokens": 100, "completion_tokens": 10, "cost": 0}})
results.append(ok(_orr.usage.cost == 0.0123 and BG.cost(_orr.usage, "anthropic/claude-sonnet-5.5") == 0.0123 and BG.cost(_orz.usage, "x/y") == 0.0,
                  "OpenRouter：响应里带实际花费就用它（免费模型的 0 也算），不按价格表"))
_who("deepseek")
_dc = LM.from_response({"choices": [{"message": {"content": "好"}}], "usage": {"prompt_tokens": 1000, "completion_tokens": 10, "cost": 9.9}})
results.append(ok(not hasattr(_dc.usage, "cost") and BG.cost(_dc.usage, "deepseek-flash") < 0.01, "别家没写 cost_key 的：usage 里的 cost 不认，照价格表算"))
_who("openrouter")
_orm = LM.from_response({"choices": [{"message": {"content": "好", "reasoning": "想", "reasoning_details": [{"type": "reasoning.text", "text": "想", "index": 0}]}}]})
_orb = LM.to_messages(None, [{"role": "assistant", "content": _orm.content}])[0]
results.append(ok(_orb["reasoning"] == "想" and _orb["reasoning_details"] == [{"type": "reasoning.text", "text": "想", "index": 0}],
                  "OpenRouter：reasoning 和 reasoning_details 原样带回"))
_who("ollama")
_olm = LM.from_response({"choices": [{"message": {"content": "好", "reasoning": "想想", "tool_calls": [
    {"id": "call_1", "type": "function", "function": {"name": "click", "arguments": '{"x":1}'}}]}}]})
_olb = LM.to_messages(None, [{"role": "assistant", "content": _olm.content}])[0]
results.append(ok(_olb["reasoning"] == "想想" and _olb["tool_calls"][0]["function"]["arguments"] == '{"x":1}', "Ollama：推理内容在 reasoning 字段，原样带回"))
results.append(ok(not {"thinking", "reasoning_effort", "reasoning"} & set(LM.to_request(_chat)), "Ollama：预设里不默认传思考参数（不支持思考的模型会 400）"))
LM.STYLE = "ollama"
results.append(ok(LM.to_request(_chat)["reasoning_effort"] == "none" and "reasoning_effort" not in LM.to_request(_plan),
                  "Ollama：.env 里选了 MONIKA_LLM_THINK=ollama 时，少想传 none，认真想不传"))
_oll = LM.Compat("http://fake.test/v1", "", transport=_hx.MockTransport(lambda req: _hx.Response(400, text='{"error":{"message":"registry.ollama.ai/library/x:latest does not support tools"}}')))
try:
    _oll.create(model="x", max_tokens=10, messages=[{"role": "user", "content": "x"}]); _e = ""
except RuntimeError as e:
    _e = str(e)
try:
    with _oll.stream(model="x", max_tokens=10, messages=[{"role": "user", "content": "x"}]): pass
    _e2 = ""
except RuntimeError as e:
    _e2 = str(e)
results.append(ok(_e.startswith("400 ") and "does not support tools" in _e and "不支持调工具" in _e and "不支持调工具" in _e2, "Ollama：模型不支持工具的报错，原文后面接一句人话（普通和流式都是）"))
_who("deepseek")
results.append(ok("不支持调工具" not in LM._http_error(400, "x does not support tools"), "别家的报错不接 Ollama 的人话"))
_who("ollama")
import config as _cfg, io, contextlib
_old_cfg = (LM.COMPAT, LM.LLM_BASE, _cfg.MODEL)
LM.COMPAT, LM.LLM_BASE, _cfg.MODEL = True, "http://localhost:11434/v1", "qwen3"
_buf = io.StringIO()
with contextlib.redirect_stdout(_buf):
    LM.make_client()
LM.COMPAT, LM.LLM_BASE, _cfg.MODEL = _old_cfg
results.append(ok("OLLAMA_CONTEXT_LENGTH" in _buf.getvalue(), "Ollama：启动时提醒上下文长度怎么设"))
# ---- 模型能力声明：不能调工具的模型，请求里不带 tools；启动提醒；自检；.env.example
_who("deepseek")
LM.LLM_PRESET = {**LM.LLM_PRESET, "no_tools": ("only-chat",)}
_nt = dict(_kw, model="only-chat")
results.append(ok(LM.tools_ok("m1") and not LM.tools_ok("only-chat") and "tools" in LM.to_request(dict(_kw, model="m1"))
                  and "tools" not in LM.to_request(_nt) and bool(LM.to_request(_nt)["messages"]), "能力声明：预设表里 no_tools 的模型，请求不带 tools"))
os.environ["MONIKA_LLM_TOOLS"] = "1"
_on = LM.tools_ok("only-chat") and "tools" in LM.to_request(_nt)
os.environ["MONIKA_LLM_TOOLS"] = "0"
_off = not LM.tools_ok("m1") and "tools" not in LM.to_request(dict(_kw, model="m1"))
del os.environ["MONIKA_LLM_TOOLS"]
results.append(ok(_on and _off, "能力声明：MONIKA_LLM_TOOLS=1/0 优先于预设表"))
from mind import consolidate as _cons
_old_m = (_cfg.MODEL, _cfg.CHAT_MODEL, _cfg.PLAN_MODEL, _cons.MEMORY_MODEL, LM.COMPAT, LM.LLM_BASE)
_cfg.MODEL, _cfg.CHAT_MODEL, _cfg.PLAN_MODEL, _cons.MEMORY_MODEL = "m1", "m1", "only-chat", "m1"
LM.COMPAT, LM.LLM_BASE = True, "http://localhost:11434/v1"
_buf = io.StringIO()
with contextlib.redirect_stdout(_buf):
    LM.make_client()
_warn = _buf.getvalue()
_cfg.PLAN_MODEL = "m1"
_buf = io.StringIO()
with contextlib.redirect_stdout(_buf):
    LM.make_client()
results.append(ok("only-chat" in _warn and "只能聊天" in _warn
                  and "只能聊天" not in _buf.getvalue() and LM.models_in_use() == ["m1"], "能力声明：有分工模型不能调工具时启动提醒一行，都能就不提醒"))
_cfg.MODEL, _cfg.CHAT_MODEL, _cfg.PLAN_MODEL, _cons.MEMORY_MODEL, LM.COMPAT, LM.LLM_BASE = _old_m

# 自检（core/check.py）：按脚本回答的假 client
from core import check as CK
import base64, re
from config import BASE as _BASE
class _FakeSt:
    def __init__(self, kw, fail): self.fail = fail
    def __enter__(self):
        if self.fail: raise RuntimeError("流式坏了")
        return self
    def __exit__(self, *a): pass
    def __iter__(self): return iter([NS(type="content_block_delta", delta=NS(type="text_delta", text="好"))])
    def get_final_message(self): return NS(usage=NS(input_tokens=5, output_tokens=2))
class _FakeCk:
    """按请求里有什么回答：tools → tool_use；output_config → JSON；图片 → 颜色；否则一个词。down 是连不上时的出错文字。"""
    def __init__(self, down="", tools=True, stream_ok=True):
        self.down, self.tools, self.stream_ok, self.seen = down, tools, stream_ok, []
    messages = property(lambda self: self)
    def create(self, **kw):
        self.seen.append(kw)
        if self.down: raise RuntimeError(self.down)
        if kw.get("tools") and self.tools: return NS(content=[NS(type="tool_use", id="1", name="ping", input={"word": "hi"})], stop_reason="tool_use")
        if kw.get("tools"): return NS(content=[NS(type="text", text="我不会")], stop_reason="end_turn")
        if kw.get("output_config"): return NS(content=[NS(type="text", text='{"color": "红", "number": 3}')], stop_reason="end_turn")
        if any(isinstance(m["content"], list) and m["content"][0]["type"] == "image" for m in kw["messages"]): return NS(content=[NS(type="text", text="红色")], stop_reason="end_turn")
        return NS(content=[NS(type="text", text="好")], stop_reason="end_turn")
    def stream(self, **kw): return _FakeSt(kw, not self.stream_ok)
_lines = []
_all = CK.run(_FakeCk(), ["m1"], out=_lines.append)
_txt = "\n".join(_lines)
results.append(ok(len(_all) == 5 and all(r["ok"] is True for r in _all) and CK.passed(_all) and "全部通过" in _txt
                  and {r["item"] for r in _all} == {"连接", "调工具", "看图", "JSON", "流式"}, "自检：全过 → 五项都对、总结说可以用了"))
_cl = _FakeCk()
CK.run(_cl, ["m1"], out=lambda *_: None)
_img = next(m["content"][0] for k in _cl.seen for m in k["messages"] if isinstance(m["content"], list))
_raw = base64.b64decode(_img["source"]["data"])
results.append(ok(_raw[:8] == b"\x89PNG\r\n\x1a\n" and all(k["max_tokens"] >= 512 for k in _cl.seen), "自检：造的图是合法 PNG，每次请求 max_tokens 不少于 512"))
LM.LLM_PRESET = {**LM.LLM_PRESET, "no_tools": ("m1",), "blind": ("m1",)}
_cl = _FakeCk()
_lines = []
_nt_r = CK.run(_cl, ["m1"], out=_lines.append)
_txt = "\n".join(_lines)
_by = {r["item"]: r for r in _nt_r}
results.append(ok(_by["调工具"]["ok"] is None and "不能调工具（预设）" in _by["调工具"]["detail"] and "看不了图（预设）" in _by["看图"]["detail"]
                  and not any(k.get("tools") or isinstance(k["messages"][0]["content"], list) for k in _cl.seen) and not CK.passed(_nt_r)
                  and "不能调工具" in _txt and "只能聊天" in _txt and "看不了屏幕" in _txt, "自检：预设说不能调工具、看不了图的，不发请求，总结讲对她的影响"))
_who("deepseek")
_lines = []
_down = CK.run(_FakeCk(down="401 Unauthorized: invalid api key"), ["m1"], out=_lines.append)
_txt = "\n".join(_lines)
results.append(ok(_down[0]["ok"] is False and "401" in _down[0]["detail"] and "key" in _down[0]["detail"] and all(r["ok"] is None for r in _down[1:])
                  and not CK.passed(_down) and "连不上或不能说话" in _txt, "自检：连不上 → 打印出错原文和最可能的原因，后面几项不试"))
_lines = []
_part = CK.run(_FakeCk(tools=False, stream_ok=False), ["m1"], out=_lines.append)
_by = {r["item"]: r for r in _part}
results.append(ok(_by["连接"]["ok"] and _by["调工具"]["ok"] is False and _by["流式"]["ok"] is False and "流式坏了" in _by["流式"]["detail"] and _by["JSON"]["ok"]
                  and "操作电脑" in "\n".join(_lines), "自检：一项失败不影响后面的项"))
_old_p = LM.PRICE
LM.PRICE = None
_pv = (CK.where_price("claude-haiku-5-5"), CK.where_price("deepseek-flash"), CK.where_price("没价的模型"))
LM.PRICE = (1.0, 2.0)
_pv += (CK.where_price("没价的模型"),)
LM.PRICE = _old_p
results.append(ok("价目表" in _pv[0] and "预设表" in _pv[1] and "MONIKA_LLM_PRICE" in _pv[2] and "最贵" in _pv[2] and ".env" in _pv[3], "自检：价格从哪来（内置 / 预设表 / .env / 没有就提醒填）"))
_ex = (_BASE / ".env.example").read_text(encoding="utf-8")
_names = set(re.findall(r"^#?\s*(MONIKA_LLM[A-Z_]*)=", _ex, re.M))
_code = "".join(f.read_text(encoding="utf-8") for f in _BASE.rglob("*.py") if ".venv" not in f.parts and "dev" not in f.parts)
results.append(ok(bool(_names) and all(n in _code for n in _names) and "MONIKA_LLM_TOOLS" in _names and not re.search(r"sk-[A-Za-z0-9_-]{10,}", _ex)
                  and bool(re.search(r"^ANTHROPIC_API_KEY=$", _ex, re.M)) and not re.search(r"^[A-Z_]+=\S", _ex, re.M), ".env.example：变量名在代码里都有、没有真 key 的样子、必填项留空"))
# 上下文窗口：别家的小窗口照它收紧历史的几个阈值；不知道窗口、窗口比 Claude 的阈值还大都不动
_f0, _f = H.fit(0, 4096), H.fit(64000, 4096)
results.append(ok(_f0 == H.fit(2_000_000, 4096) and _f0["CTX_LIMIT"] == H.CTX_LIMIT and _f["CTX_LIMIT"] == int(64000 * 0.9) - 4096
                  and _f["HISTORY_TOKENS"] == _f["CTX_LIMIT"] - H.BASE_TOKENS and _f["COMPACT_TOKENS"] <= _f["HISTORY_TOKENS"] // 2
                  and _f["TASK_TOKENS"] <= _f["HISTORY_TOKENS"] and H.fit(20000, 4096)["HISTORY_TOKENS"] == 4000, "上下文窗口：小窗口收紧历史阈值，大窗口和不知道的不动"))
from core import providers as _PV
_old_c = LM.COMPAT
LM.COMPAT, LM.LLM_PRESET = True, _PV.PRESETS["ollama"]
_w = [LM.window()]
os.environ["MONIKA_LLM_CONTEXT"] = "32768"
_w.append(LM.window())
LM.LLM_PRESET = _PV.PRESETS["deepseek"]
os.environ.pop("MONIKA_LLM_CONTEXT")
_w.append(LM.window())
LM.COMPAT = False
_w.append(LM.window())
LM.COMPAT = _old_c
results.append(ok(_w == [64000, 32768, 0, 0], "上下文窗口：预设表有就用，.env 的 MONIKA_LLM_CONTEXT 优先，没写是 0，用 Claude 时不管"))


# 说完判定：关不掉思考的模型给够 token（不然 4 个全用在想上，每次都判不了）
class _FakeTurn:
    def __init__(self): self.seen = []
    @property
    def messages(self): return self
    def create(self, **kw):
        self.seen.append(kw)
        return NS(content=[NS(type="text", text="没")], usage=NS(input_tokens=10, output_tokens=1))


_old_q, _old_se = LM.QUIET, TN.SMART_END
TN.SMART_END = True
_tc = _FakeTurn()
_v = [TN.finished(_tc, "我想说的是那个")]
LM.QUIET = False
_v.append(TN.finished(_tc, "我想说的是那个"))
LM.QUIET, TN.SMART_END = _old_q, _old_se
results.append(ok(_v == [False, False] and [k["max_tokens"] for k in _tc.seen] == [4, 512], "说完判定：关得掉思考的给 4 个 token，关不掉的给 512"))


# 整理记忆的格式校验：不合格式就把错处告诉它、重写一次；还不对才失败
def _blank(s):
    if "enum" in s:
        return s["enum"][0]
    t = s.get("type")
    return {k: _blank(v) for k, v in s.get("properties", {}).items()} if t == "object" else [] if t == "array" else 0 if t == "integer" else ""


_good = _blank(CS.SCHEMA)
_bad = {**_good, "memories": [{"name": "x", "type": "不存在的种类", "importance": "高", "keys": "芒果"}], "forget": "旧的"}
_pb = LM.problems(_bad, CS.SCHEMA)
results.append(ok(LM.problems(_good, CS.SCHEMA) == [] and LM.problems({"summary": "只有这个"}, CS.SCHEMA) == [] and any("importance 应该是 integer" in x for x in _pb)
                  and any(".memories[0].type 只能是" in x for x in _pb) and any(".memories[0].keys 应该是 array" in x for x in _pb) and any(".forget 应该是 array" in x for x in _pb)
                  and LM.problems(True, {"type": "integer"}) != [], "格式校验：类型错、不在可选值里的查得出；缺字段不算（读的一方按默认值处理）"))


class _FakeJson(_FakeTurn):
    def __init__(self, *answers): super().__init__(); self.answers = list(answers)
    def create(self, **kw):
        self.seen.append({**kw, "messages": list(kw["messages"])})
        return NS(content=[NS(type="text", text=self.answers.pop(0))], usage=NS(input_tokens=10, output_tokens=10), stop_reason="end_turn")


_jc = _FakeJson(json.dumps(_bad, ensure_ascii=False), json.dumps(_good, ensure_ascii=False))
_got = CS._json_call(_jc, "整理", "记录")
_jc2 = _FakeJson(json.dumps(_bad, ensure_ascii=False), json.dumps(_bad, ensure_ascii=False))
try:
    CS._json_call(_jc2, "整理", "记录")
    _err = ""
except ValueError as e:
    _err = str(e)
results.append(ok(_got == _good and len(_jc.seen) == 2 and "importance 应该是 integer" in _jc.seen[1]["messages"][-1]["content"] and _jc.seen[1]["messages"][-2]["role"] == "assistant"
                  and len(_jc2.seen) == 2 and "格式不对" in _err, "整理记忆：格式不对带着错处重写一次就收下，两次都不对才算失败"))

LM.LLM, LM.LLM_PRESET, LM.STYLE = _keep
TK.FILE.unlink(missing_ok=True)  # 这里和前面设的任务带着写死的日期，留着的话后面的测试服务会先去跑它
