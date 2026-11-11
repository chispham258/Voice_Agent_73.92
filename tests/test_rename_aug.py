import copy
import json
import random

from lifemate.rename_aug import rename_record, selected


def _tool(name, props, required=(), desc=""):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": {p: {"type": "string", "description": ""} for p in props}, "required": list(required)}}}


def _call(i, name, args):
    return {"role": "assistant", "content": "", "reasoning": "", "tool_calls": [
        {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}]}


REC = {
    "id": "train_0001", "variant": "zeroshot_cot",
    "tools": [
        _tool("smart_home.get_status", ["room"]),
        _tool("smart_home.light_set", ["device_id", "brightness"], ["device_id"], "Gọi smart_home.get_status trước để lấy ID"),
        _tool("sys.ask_missing_info", ["tool_name", "params"], ["tool_name", "params"]),
    ],
    "messages": [
        {"role": "system", "content": "Ví dụ: smart_home.light_set để đặt độ sáng."},
        {"role": "user", "content": "giảm đèn phòng khách"},
        {**_call(0, "smart_home.get_status", {}), "reasoning": "gọi smart_home.get_status rồi đặt device_id, room"},
        {"role": "tool", "tool_call_id": "c0", "content": json.dumps({"room": "phòng khách", "id": "light_1"}, ensure_ascii=False)},
        _call(1, "smart_home.light_set", {"device_id": "light_1", "brightness": 50}),
        _call(2, "sys.ask_missing_info", {"tool_name": "smart_home.light_set", "params": ["device_id"]}),
    ],
}
SYN = {"smart": ["intelligent"], "home": ["house"], "get": ["fetch"], "status": ["state"], "light": ["lamp"],
       "set": ["adjust"], "device": ["appliance"], "brightness": ["luminance"], "room": ["area"]}


def test_tool_and_args_renamed_in_schema():
    new, tmap, amap = rename_record(REC, SYN, random.Random(0))
    names = [t["function"]["name"] for t in new["tools"]]
    assert names == ["intelligent_house.fetch_state", "intelligent_house.lamp_adjust", "sys.ask_missing_info"]
    light = new["tools"][1]["function"]["parameters"]
    assert list(light["properties"]) == ["appliance_id", "luminance"] and light["required"] == ["appliance_id"]
    assert list(new["tools"][2]["function"]["parameters"]["properties"]) == ["tool_name", "params"]
    assert "intelligent_house.fetch_state" in new["tools"][1]["function"]["description"]
    assert "intelligent_house.lamp_adjust" in new["messages"][0]["content"] and new["renamed"] is True


def test_call_arguments_keys_renamed():
    new, _, _ = rename_record(REC, SYN, random.Random(0))
    calls = [tc["function"] for m in new["messages"] for tc in m.get("tool_calls") or []]
    assert calls[1] == {"name": "intelligent_house.lamp_adjust", "arguments": '{"appliance_id": "light_1", "luminance": 50}'}
    assert json.loads(calls[2]["arguments"]) == {"tool_name": "intelligent_house.lamp_adjust", "params": ["appliance_id"]}
    assert calls[2]["name"] == "sys.ask_missing_info"


def test_reasoning_and_tool_results():
    new, _, _ = rename_record(REC, SYN, random.Random(0))
    assert new["messages"][2]["reasoning"] == "gọi intelligent_house.fetch_state rồi đặt appliance_id, room"
    assert new["messages"][3]["content"] == REC["messages"][3]["content"]
    assert REC["tools"][0]["function"]["name"] == "smart_home.get_status"


def test_arg_renamed_consistently_across_tools():
    rec = copy.deepcopy(REC)
    rec["tools"][0]["function"]["parameters"]["properties"]["device_id"] = {"type": "string"}
    new, _, amap = rename_record(rec, SYN, random.Random(0))
    assert amap["device_id"] == "appliance_id"
    assert all("appliance_id" in t["function"]["parameters"]["properties"] for t in new["tools"][:2])


def test_collision_keeps_original():
    new, tmap, _ = rename_record(REC, {"get": ["light"], "status": ["set"]}, random.Random(0))
    assert tmap.get("smart_home.get_status", "smart_home.get_status") == "smart_home.get_status"
    assert [t["function"]["name"] for t in new["tools"]][:2] == ["smart_home.get_status", "smart_home.light_set"]


def test_arg_collision_within_tool_keeps_original():
    rec = copy.deepcopy(REC)  # brightness -> device_id would clash with device_id kept? use syn mapping both to same
    new, _, amap = rename_record(rec, {"device": ["level"], "brightness": ["level_id"]}, random.Random(0))
    props = list(new["tools"][1]["function"]["parameters"]["properties"])
    assert len(set(props)) == 2 and props == ["device_id", "brightness"]


def test_selected_fraction_and_determinism():
    picks = [selected(f"train_{i:04d}", "zeroshot_out") for i in range(3000)]
    assert 0.30 < sum(picks) / 3000 < 0.37
    assert picks == [selected(f"train_{i:04d}", "zeroshot_out") for i in range(3000)]


def test_distinct_tokens_get_distinct_synonyms():
    rec = {**copy.deepcopy(REC), "tools": [_tool("bill_payment.pay", ["bill_id"]), _tool("ride.cancel", [])], "messages": []}
    syn = {"bill": ["charge"], "payment": ["charge", "fee"], "ride": ["bill", "trip"]}
    for seed in range(20):
        new, _, _ = rename_record(rec, syn, random.Random(seed))
        names = [t["function"]["name"] for t in new["tools"]]
        assert names[0] == "charge_fee.pay" and names[1] == "trip.cancel"  # no reuse, no original token
