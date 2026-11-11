from lifemate.prompt import build_tools, to_openai_tool
from lifemate.write_policy import META_ARGS, WritePolicy, build_exempt

CAT = {
    "reminders.create": {"kind": "write", "parameters": {
        "properties": {"content": {}, "time": {}, "repeat": {"type": "string"}}, "required": ["content", "time"]}},
    "video_meeting.create": {"kind": "write", "parameters": {
        "properties": {"title": {}, "attendees": {}}, "required": ["title"]}},
    "sms.send": {"kind": "write", "parameters": {
        "properties": {"contact_id": {}, "phone_number": {}, "content": {}, "note": {}}, "required": ["content"],
        "x-one-of": [["contact_id"], ["phone_number", "note"]]}},
    "alarm.update": {"kind": "write", "parameters": {
        "properties": {"alarm_id": {}, "label": {}, "enabled": {}}, "required": ["alarm_id"]}},
    "contacts.search": {"kind": "read", "parameters": {"properties": {"note": {}}, "required": []}},
    "x.must": {"kind": "write", "parameters": {"properties": {"note": {}}, "required": ["note"]}},
}


def _rows(calls):
    return [{"label": {"tool_calls": [c]}} for c in calls]


def test_exempt_when_gold_uses_meta_arg_often():
    rows = _rows([{"name": "video_meeting.create", "arguments": {"title": "a", "attendees": ["x"]}}] * 3
                 + [{"name": "video_meeting.create", "arguments": {"title": "a"}}] * 7
                 + [{"name": "reminders.create", "arguments": {"content": "a", "time": "t"}}] * 10)
    assert build_exempt(rows, CAT, max_rate=0.2, min_n=5) == {"video_meeting.create": ["attendees"]}


def test_meta_args_rules():
    p = WritePolicy(CAT, {"video_meeting.create": ["attendees"]})
    assert p.meta("reminders.create") == {"repeat"}
    assert p.meta("video_meeting.create") == set()          # exempt
    assert p.meta("sms.send") == set()                      # note sits in an x-one-of group
    assert p.meta("alarm.update") == {"label"}              # enabled is not a meta arg
    assert p.meta("contacts.search") == set()               # reads untouched
    assert p.meta("x.must") == set()                        # required never touched
    assert p.meta("unknown.tool") == set()


def test_rewrite_drops_meta_args_only():
    p = WritePolicy(CAT, {})
    assert p.rewrite("reminders.create", {"content": "a", "time": "t", "repeat": "once"}) == {"content": "a", "time": "t"}
    assert p.rewrite("alarm.update", {"alarm_id": "1", "enabled": False, "label": "x"}) == {"alarm_id": "1", "enabled": False}


def test_hide_removes_meta_from_tool_schema():
    p = WritePolicy(CAT, {})
    t = to_openai_tool(CAT["reminders.create"] | {"name": "reminders.create"}, hide=p.meta("reminders.create"))
    assert set(t["function"]["parameters"]["properties"]) == {"content", "time"}


def test_optional_hint_on_remaining_optional_args():
    t = to_openai_tool(CAT["alarm.update"] | {"name": "alarm.update"}, hint=True)
    props = t["function"]["parameters"]["properties"]
    assert "Tùy chọn" in props["enabled"]["description"] and "description" not in props["alarm_id"]


def test_build_tools_passes_policy():
    item = {"context": {"installed_apps": {"r": {"tools": ["reminders.create"]}}}}
    cat = {k: v | {"name": k} for k, v in CAT.items()}
    tools = build_tools(item, cat, policy=WritePolicy(cat, {}))
    assert "repeat" not in tools[0]["function"]["parameters"]["properties"]


def test_meta_list_is_metadata_only():
    assert not META_ARGS & {"color", "speed", "enabled", "title", "location", "device", "phone_number"}
