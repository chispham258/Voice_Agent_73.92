"""Chat messages and OpenAI-format tools for one sample (oracle: transcripts instead of ASR)."""
import json
from datetime import datetime, timedelta

_PROP_KEYS = ("type", "description", "enum", "items", "format", "minimum", "maximum")
OPTIONAL_HINT = "Tùy chọn: chỉ điền khi người dùng nói rõ giá trị này."
# Plan E (SFT v3, EffectWorld 2610.35981): the catalog `kind` of a tool, shown at the start of its description.
EFFECT_LABELS = {"read": "[Chỉ đọc, không thay đổi gì] ", "write": "[Thay đổi trạng thái] "}

SYSTEM_PROMPT = """Bạn là trợ lý giọng nói trên thiết bị không màn hình. Bạn chỉ hành động bằng cách gọi tool; người dùng không đọc câu trả lời chữ.
Quy tắc:
- Chỉ gọi tool có trong danh sách. Cần ID (thiết bị, liên hệ, sự kiện...) thì gọi tool đọc tương ứng trước để lấy ID; không đoán ID.
- Không gọi tool đọc khi không cần cho yêu cầu.
- Chỉ truyền tham số bắt buộc và tham số người dùng nói rõ; không tự thêm tham số tùy chọn (nhãn, lặp lại, bộ lọc...) khi người dùng không yêu cầu.
- Số người dùng đọc bằng chữ (số điện thoại, số tiền, giờ) đổi sang chữ số; không dùng giá trị ví dụ trong mô tả tool.
- Thiếu tham số bắt buộc mà không suy ra được (từ yêu cầu, lịch sử hội thoại, ngữ cảnh hoặc kết quả tool), hoặc tìm thấy nhiều kết quả không phân biệt được: gọi sys.ask_missing_info với tool_name là tool định gọi và params là danh sách tham số còn thiếu, rồi dừng.
- Yêu cầu không app nào làm được, người dùng tự hủy hoặc bảo đừng làm, hoặc câu không phải mệnh lệnh: không gọi tool nào.
- Yêu cầu có điều kiện ("nếu mai mưa thì..."): kiểm tra điều kiện bằng tool trước; điều kiện sai thì dừng.
- Thời gian dùng ISO-8601 có múi giờ (ví dụ 2026-11-16T17:00:00+07:00), tính từ thời điểm hiện tại trong ngữ cảnh.
- Làm xong mọi việc được yêu cầu thì trả lời ngắn và không gọi thêm tool."""


def to_openai_tool(spec: dict, hide=(), hint: bool = False, effect: bool = False) -> dict:
    """hide: arg names left out of the schema (write_policy meta args); hint: mark optional args as such;
    effect: prefix the description with the read/write label of the catalog `kind`."""
    params = spec.get("parameters") or {}
    required = set(params.get("required") or [])
    props = {}
    for k, p in (params.get("properties") or {}).items():
        if k in hide:
            continue
        q = {key: p[key] for key in _PROP_KEYS if key in p}
        if p.get("x-ref"):
            q["description"] = (q.get("description", "") + f" (ID từ {p['x-ref']})").strip()
        if hint and k not in required:
            q["description"] = (q.get("description", "") + " " + OPTIONAL_HINT).strip()
        props[k] = q
    desc = (EFFECT_LABELS.get(spec.get("kind"), "") if effect else "") + spec.get("description", "")
    groups = params.get("x-one-of")
    if groups:
        desc += " Cần một trong: " + " / ".join(" + ".join(g) for g in groups)
    return {"type": "function", "function": {
        "name": spec["name"], "description": desc,
        "parameters": {"type": "object", "properties": props, "required": params.get("required", [])}}}


def build_tools(item: dict, catalog: dict, policy=None, hint: bool = False, effect: bool = False) -> list[dict]:
    """policy: a write_policy.WritePolicy whose meta args are hidden from the schema."""
    names = [t for a in item["context"]["installed_apps"].values() for t in a["tools"]]
    return [to_openai_tool(catalog[n], hide=policy.meta(n) if policy else (), hint=hint, effect=effect)
            for n in names + ["sys.ask_missing_info"] if n in catalog]


def oracle_texts(item: dict) -> tuple[str, list[str]]:
    return item["audio_text"], [t["audio_text"] for t in item["history"] if t["role"] == "user"]


def asr_texts(item: dict, hyps: dict[tuple[str, str], str]) -> tuple[str, list[str]]:
    """Same shape as oracle_texts, from ASR hyps keyed (id, turn); turns are "u1", "u2", ... and "final"."""
    n = sum(t["role"] == "user" for t in item["history"])
    return hyps.get((item["id"], "final"), ""), [hyps.get((item["id"], f"u{k}"), "") for k in range(1, n + 1)]


WEEKDAYS = ("Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ Nhật")
CALENDAR_RULES = """- "thứ X tuần sau" là ngày trong dòng "Tuần sau"; "thứ X này" / "thứ X tuần này" là ngày trong dòng "Tuần này".
- "X giờ kém Y" = X-1 giờ (60-Y) phút: "tám giờ kém mười lăm" = 7:45; buổi tối thì 19:45.
- Giờ buổi chiều/tối cộng 12: "bảy giờ tối" = 19:00, "ba giờ chiều" = 15:00."""


def calendar_text(current_time: str) -> str:
    """Dates of this and next calendar week (Mon-Sun): the small LLM miscounts "thứ ba tuần sau" (gold: next week's)."""
    now = datetime.fromisoformat(current_time)
    mon = now.date() - timedelta(days=now.weekday())
    week = lambda start: ", ".join(f"{WEEKDAYS[i]} {start + timedelta(days=i)}" for i in range(7))  # noqa: E731
    return (f"Lịch:\nHôm nay: {WEEKDAYS[now.weekday()]} {now.date()}\nTuần này: {week(mon)}\n"
            f"Tuần sau: {week(mon + timedelta(days=7))}\n{CALENDAR_RULES}")


def _system(item: dict, extra: str = "", calendar: bool = False) -> str:
    ctx = item["context"]
    info = {k: ctx[k] for k in ("current_time", "timezone", "location", "user_profile") if k in ctx}
    head = SYSTEM_PROMPT + (f"\n\n{extra}" if extra else "")
    cal = f"\n\n{calendar_text(ctx['current_time'])}" if calendar and ctx.get("current_time") else ""
    return head + "\n\nNgữ cảnh:\n" + json.dumps(info, ensure_ascii=False) + cal


def build_messages(item: dict, user_text: str, history_texts: list[str], extra: str = "",
                   calendar: bool = False, demos: str = "") -> list[dict]:
    """extra: text appended to the system rules (config "prompt_extra_file", e.g. teacher few-shot).
    calendar: append this/next week's dates and time-reading rules (config "calendar").
    demos: text at the very end of the system prompt, where SFT few-shot examples hold their demos."""
    system = _system(item, extra, calendar) + (f"\n\n{demos}" if demos else "")
    msgs = [{"role": "system", "content": system}]
    users = iter(history_texts)
    for t, turn in enumerate(item["history"]):
        if turn["role"] == "user":
            msgs.append({"role": "user", "content": next(users)})
            continue
        calls = turn.get("tool_calls") or []
        m = {"role": "assistant", "content": turn.get("text", "")}
        if calls:
            m["tool_calls"] = [{"id": f"h{t}_{k}", "type": "function", "function": {
                "name": c["name"], "arguments": json.dumps(c.get("arguments") or {}, ensure_ascii=False)}}
                for k, c in enumerate(calls)]
        msgs.append(m)
        results = turn.get("tool_results") or [{"ok": True}] * len(calls)
        for k, res in enumerate(results):
            msgs.append({"role": "tool", "tool_call_id": f"h{t}_{k}", "content": json.dumps(res, ensure_ascii=False)})
    msgs.append({"role": "user", "content": user_text})
    return msgs


def max_prompt_tokens(rows: list[dict], catalog: dict, model: str = "Qwen/Qwen3.5-4B") -> int:
    """Largest first-turn prompt (chat template + tools) over rows, in model tokens."""
    from transformers import AutoTokenizer

    def local(msgs):  # HF templates (Qwen3.5) iterate arguments as a mapping; the OpenAI wire format sends a JSON string
        return [{**m, "tool_calls": [{**c, "function": {**c["function"], "arguments": json.loads(c["function"]["arguments"])}}
                                     for c in m["tool_calls"]]} if m.get("tool_calls") else m for m in msgs]

    tok = AutoTokenizer.from_pretrained(model)
    return max(len(tok(tok.apply_chat_template(local(build_messages(r, *oracle_texts(r))), tools=build_tools(r, catalog),
                                               tokenize=False, add_generation_prompt=True))["input_ids"]) for r in rows)
