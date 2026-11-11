import json

import pytest

from lifemate.fewshot import HEADER, FewShot, TraceFewShot, mask_ids
from lifemate.sft_data import DEMO_HEAD


def row(id_, text, calls, apps=("smart_home", "banking")):
    return {"id": id_, "audio_text": text, "history": [],
            "context": {"installed_apps": {a: {"tools": []} for a in apps}},
            "label": {"tool_calls": [{"name": n, "arguments": a} for n, a in calls]}}


LIGHT = [("smart_home.list_devices", {}), ("smart_home.set_power", {"device_id": "d1", "on": True})]
PAY = [("banking.transfer", {"to": "mẹ", "amount": 500000})]


def test_select_most_similar():
    fs = FewShot([row("a", "chuyển tiền cho mẹ", PAY), row("b", "bật đèn phòng ngủ", LIGHT)], k=1)
    assert [e["id"] for e in fs.select(row("t", "x", []), "bật đèn phòng khách")] == ["b"]


def test_eligibility_installed_apps():
    pool = [row("a", "bật đèn phòng khách", LIGHT), row("b", "bật đèn phòng khách đi", [])]
    target = row("t", "", [], apps=("banking",))
    assert [e["id"] for e in FewShot(pool, k=3).select(target, "bật đèn phòng khách")] == ["b"]


def test_excludes_self_and_dev():
    pool = [row("t", "bật đèn", LIGHT), row("d", "bật đèn", PAY), row("x", "bật đèn lên", [])]
    fs = FewShot(pool, k=3, exclude_ids={"d"})
    assert [e["id"] for e in fs.select(row("t", "", []), "bật đèn")] == ["x"]


def test_dedup_call_sequence():
    other = [("smart_home.list_devices", {}), ("smart_home.set_power", {"device_id": "d2", "on": False})]
    pool = [row("a", "bật đèn phòng khách", LIGHT), row("b", "tắt đèn phòng ngủ", other), row("c", "chuyển tiền", PAY)]
    ids = [e["id"] for e in FewShot(pool, k=3).select(row("t", "", []), "bật đèn phòng khách")]
    assert ids[0] == "a" and "b" not in ids and "c" in ids


def test_tie_break_by_id():
    pool = [row("b2", "bật đèn", LIGHT), row("b1", "bật đèn", PAY)]
    assert [e["id"] for e in FewShot(pool, k=2).select(row("t", "", []), "bật đèn")] == ["b1", "b2"]


def test_unseen_drops_shared_apps():
    pool = [row("a", "bật đèn", LIGHT), row("b", "bật đèn", PAY)]
    target = row("t", "", [("smart_home.list_devices", {})])
    assert [e["id"] for e in FewShot(pool, k=3, unseen=True).select(target, "bật đèn")] == ["b"]


def test_mask_nested_ids():
    v = {"device_id": "d1", "items": [{"contact_id": "c"}], "id": 3, "name": "x"}
    assert mask_ids(v) == {"device_id": "<ID>", "items": [{"contact_id": "<ID>"}], "id": "<ID>", "name": "x"}


def test_text_format():
    pool = [row("a", "Bật đèn phòng khách", LIGHT), row("b", "thôi khỏi bật đèn", [])]
    txt = FewShot(pool, k=2).text(row("t", "", []), "bật đèn phòng khách")
    lines = txt.split("\n")
    assert lines[0] == HEADER
    assert lines[1] == ('1. "Bật đèn phòng khách" → smart_home.list_devices({}); '
                        'smart_home.set_power(' + json.dumps({"device_id": "<ID>", "on": True}, ensure_ascii=False) + ')')
    assert lines[2] == '2. "thôi khỏi bật đèn" → (không gọi tool)'


def test_empty_target_text():
    fs = FewShot([row("a", "bật đèn", LIGHT)], k=3)
    assert [e["id"] for e in fs.select(row("t", "", []), "")] == ["a"]


def test_fewer_than_k():
    assert len(FewShot([row("a", "bật đèn", LIGHT)], k=5).select(row("t", "", []), "bật đèn")) == 1


def test_no_examples_gives_empty_text():
    assert FewShot([], k=3).text(row("t", "", []), "bật đèn") == ""


def test_unseen_refused_off_train():
    with pytest.raises(ValueError):
        FewShot.from_config({"fewshot_k": 3, "fewshot_unseen": True}, "public_test")


def test_from_config_off():
    assert FewShot.from_config({}, "train") is None


def test_run_one_appends_examples():
    import importlib.util
    from pathlib import Path

    from lifemate.data import load_catalog, load_split

    spec = importlib.util.spec_from_file_location("run_oracle", Path(__file__).parent.parent / "scripts/run_oracle.py")
    ro = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ro)
    item = next(r for r in load_split("train") if r["id"] == "train_0001")
    catalog = load_catalog("train")
    seen = []

    def chat(messages, tools):
        seen.append(messages[0]["content"])
        return {"content": "xong", "tool_calls": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}

    pool = [row("p1", item["audio_text"], [])]
    ro.run_one(item, "train", catalog, chat, extra="RULES", fewshot=FewShot(pool, k=1))
    ro.run_one(item, "train", catalog, chat, extra="RULES")
    assert "RULES\n\n" + HEADER in seen[0] and HEADER not in seen[1] and "RULES" in seen[1]


def demo(id_, text, apps, body):
    return {"id": id_, "text": text, "apps": apps, "demo": body}


def test_trace_fewshot_uses_the_sft_demo_layout():
    fs = TraceFewShot([demo("a", "bật đèn phòng ngủ", ["smart_home"], "D-A"), demo("b", "chuyển tiền cho mẹ", ["banking"], "D-B")], k=2)
    assert fs.text(row("t", "x", []), "bật đèn phòng khách") == DEMO_HEAD + "\n\n" + "D-A\n\nD-B"


def test_trace_fewshot_skips_own_sample_uninstalled_apps_and_duplicate_ids():
    fs = TraceFewShot([demo("t", "bật đèn", ["smart_home"], "own"), demo("c", "bật đèn", ["tv"], "tv"),
                       demo("a", "bật đèn", ["smart_home"], "first"), demo("a", "bật đèn", ["smart_home"], "second")], k=3)
    assert fs.text(row("t", "x", []), "bật đèn") == DEMO_HEAD + "\n\n" + "first"


def test_trace_fewshot_empty_when_nothing_fits():
    assert TraceFewShot([demo("c", "bật đèn", ["tv"], "tv")], k=3).text(row("t", "x", []), "bật đèn") == ""


def test_from_config_picks_trace_pool(tmp_path):
    f = tmp_path / "demos.jsonl"
    f.write_text(json.dumps(demo("a", "x", [], "D")) + "\n", encoding="utf-8")
    fs = FewShot.from_config({"fewshot_k": 2, "fewshot_demos": str(f)}, "public_test")
    assert isinstance(fs, TraceFewShot) and fs.k == 2
