from lifemate.read_rewrite import ReadRewriter, build_drop_table

CAT = {
    "smart_home.get_status": {"kind": "read", "parameters": {"properties": {"room": {}, "type": {}}, "required": []}},
    "weather.get_forecast": {"kind": "read", "parameters": {"properties": {"date": {}, "location": {}}, "required": ["date"]}},
    "chat_ott.read_chat": {"kind": "read", "parameters": {"properties": {"chat_id": {}, "limit": {}}, "required": ["chat_id"]}},
    "smart_home.set_device": {"kind": "write", "parameters": {"properties": {"room": {}}, "required": []}},
}
ITEM = {"context": {"user_profile": {"city": "TP.HCM"}}}


def _rows(calls_per_row):
    return [{"label": {"tool_calls": calls}} for calls in calls_per_row]


def test_drop_table_keeps_used_args_and_required():
    rows = _rows([[{"name": "smart_home.get_status", "arguments": {}}]] * 9
                 + [[{"name": "smart_home.get_status", "arguments": {"room": "bếp"}}]]
                 + [[{"name": "weather.get_forecast", "arguments": {"date": "x"}}]] * 5)
    t = build_drop_table(rows, CAT, max_rate=0.1, min_n=5)
    # room 1/10 <= 10% dropped; required date and location never table-dropped
    assert t == {"smart_home.get_status": ["room", "type"]}


def test_drop_table_needs_min_n():
    rows = _rows([[{"name": "smart_home.get_status", "arguments": {}}]] * 4)
    assert build_drop_table(rows, CAT, max_rate=0.1, min_n=5) == {}


def test_rewrite_drops_table_args_limit_and_home_city():
    rw = ReadRewriter(CAT, {"smart_home.get_status": ["room"]})
    assert rw.rewrite("smart_home.get_status", {"room": "bếp", "type": "light"}, ITEM) == {"type": "light"}
    assert rw.rewrite("chat_ott.read_chat", {"chat_id": "c1", "limit": 5}, ITEM) == {"chat_id": "c1"}
    assert rw.rewrite("weather.get_forecast", {"date": "d", "location": "tp.hcm"}, ITEM) == {"date": "d"}
    assert rw.rewrite("weather.get_forecast", {"date": "d", "location": "Ninh Bình"}, ITEM) == {"date": "d", "location": "Ninh Bình"}


def test_rewrite_leaves_writes_and_unknown_tools():
    rw = ReadRewriter(CAT, {"smart_home.get_status": ["room"]})
    assert rw.rewrite("smart_home.set_device", {"room": "bếp"}, ITEM) == {"room": "bếp"}
    assert rw.rewrite("new_app.list", {"x": 1}, ITEM) == {"x": 1}


def test_rewrite_never_drops_required_limit():
    cat = {"a.read": {"kind": "read", "parameters": {"properties": {"limit": {}}, "required": ["limit"]}}}
    assert ReadRewriter(cat, {}).rewrite("a.read", {"limit": 3}, ITEM) == {"limit": 3}


def test_is_read():
    rw = ReadRewriter(CAT, {})
    assert rw.is_read("smart_home.get_status") and not rw.is_read("smart_home.set_device")
    assert not rw.is_read("unknown.tool")
