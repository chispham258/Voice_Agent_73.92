from lifemate.prompt import build_messages, calendar_text

ITEM = {"context": {"current_time": "2026-10-01T09:00:00+07:00", "timezone": "Asia/Ho_Chi_Minh"}, "history": []}


def test_calendar_lists_this_and_next_calendar_week():
    t = calendar_text("2026-10-01T09:00:00+07:00")  # Thursday
    assert "Hôm nay: Thứ Năm 2026-10-01" in t
    assert "Tuần này: Thứ Hai 2026-09-28" in t and "Chủ Nhật 2026-10-04" in t
    assert "Tuần sau: Thứ Hai 2026-10-05" in t and "Thứ Ba 2026-10-06" in t and "Chủ Nhật 2026-10-11" in t
    assert "kém" in t


def test_calendar_only_when_enabled():
    sys_off = build_messages(ITEM, "x", [])[0]["content"]
    sys_on = build_messages(ITEM, "x", [], calendar=True)[0]["content"]
    assert "Tuần sau" not in sys_off and "Tuần sau: Thứ Hai 2026-10-05" in sys_on
