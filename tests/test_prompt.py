import json

from lifemate.data import load_catalog, load_split
from lifemate.prompt import build_messages, build_tools, max_prompt_tokens, oracle_texts, to_openai_tool

CAT = load_catalog("train")
ROWS = load_split("train")


def test_tool_has_xref_hint():
    t = to_openai_tool(CAT["sms.send"])["function"]
    assert "contacts.contacts" in t["parameters"]["properties"]["contact_id"]["description"]
    assert "x-ref" not in json.dumps(t) and "contact_id / phone_number" in t["description"]


def test_build_tools_matches_installed():
    item = ROWS[0]
    names = [t["function"]["name"] for t in build_tools(item, CAT)]
    installed = {x for a in item["context"]["installed_apps"].values() for x in a["tools"]}
    assert names[-1] == "sys.ask_missing_info" and set(names[:-1]) == installed


def test_history_rendered_with_tool_messages():
    item = next(r for r in ROWS if r["id"] == "train_0008")
    msgs = build_messages(item, *oracle_texts(item))
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool", "user", "assistant", "tool", "user"]
    assert msgs[-1]["content"] == item["audio_text"]
    assert msgs[2]["tool_calls"][0]["function"]["name"] == "alarm.list"
    assert msgs[3]["tool_call_id"] == msgs[2]["tool_calls"][0]["id"]


def test_system_has_context():
    msgs = build_messages(ROWS[0], *oracle_texts(ROWS[0]))
    assert ROWS[0]["context"]["current_time"] in msgs[0]["content"]


def test_max_prompt_fits_16k():  # leave >= 4K for later turns
    assert max_prompt_tokens(ROWS, CAT) < 12000


def test_prompt_extra_appended_to_system_only_when_given():
    from lifemate.data import load_split
    from lifemate.prompt import SYSTEM_PROMPT, build_messages, oracle_texts

    item = next(r for r in load_split("train") if not r["history"])
    base = build_messages(item, *oracle_texts(item))
    extra = build_messages(item, *oracle_texts(item), extra="Ví dụ: X")
    assert base[0]["content"].startswith(SYSTEM_PROMPT) and "Ví dụ: X" not in base[0]["content"]
    assert extra[0]["content"].startswith(SYSTEM_PROMPT + "\n\nVí dụ: X")
    assert base[1:] == extra[1:]


def test_demos_go_at_the_very_end_of_the_system_prompt():
    item = {"context": {"current_time": "2026-11-03T08:00:00+07:00"}, "history": []}
    system = build_messages(item, "u", [], calendar=True, demos="DEMOS")[0]["content"]
    assert system.endswith("\n\nDEMOS") and system.index("Ngữ cảnh") < system.index("DEMOS")


def test_effect_label_marks_read_and_write_tools_only_when_asked():
    from lifemate.prompt import EFFECT_LABELS
    read = to_openai_tool(CAT["smart_home.get_status"], effect=True)["function"]["description"]
    write = to_openai_tool(CAT["sms.send"], effect=True)["function"]["description"]
    assert read.startswith(EFFECT_LABELS["read"]) and write.startswith(EFFECT_LABELS["write"])
    assert to_openai_tool(CAT["sms.send"])["function"]["description"] == CAT["sms.send"]["description"] + " Cần một trong: contact_id / phone_number"
    item = ROWS[0]
    descs = [t["function"]["description"] for t in build_tools(item, CAT, effect=True)]
    assert all(d.startswith(tuple(EFFECT_LABELS.values())) for d in descs[:-1])
