import json

from lifemate.rename_probe import RenamedEnv, probe_setup
from test_rename_aug import REC, SYN


class FakeEnv:
    def __init__(self):
        self.calls = []

    def validate(self, name, args):
        return {"ok": name in {"smart_home.get_status", "smart_home.light_set", "sys.ask_missing_info"}, "error": "x"}

    def call(self, name, args):
        self.calls.append((name, args))
        return {"ok": True}

    def get_tool_calls(self):
        return [{"name": n, "arguments": a} for n, a in self.calls]

    def get_state_hash(self):
        return "h"


def _setup():
    msgs = [m for m in REC["messages"][:2]]
    return probe_setup(msgs, REC["tools"], SYN, seed=0)


def test_probe_setup_renames_tools_and_messages():
    msgs, tools, mapping = _setup()
    assert [t["function"]["name"] for t in tools][:2] == ["intelligent_house.fetch_state", "intelligent_house.lamp_adjust"]
    assert "intelligent_house.lamp_adjust" in msgs[0]["content"]
    assert mapping.to_real("intelligent_house.lamp_adjust", {"appliance_id": "l1", "luminance": 5}) == \
        ("smart_home.light_set", {"device_id": "l1", "brightness": 5})


def test_env_receives_real_names_and_args():
    _, _, mapping = _setup()
    fake = FakeEnv()
    env = RenamedEnv(fake, mapping)
    assert env.validate("intelligent_house.lamp_adjust", {"appliance_id": "l1"})["ok"]
    env.call("intelligent_house.lamp_adjust", {"appliance_id": "l1", "luminance": 5})
    env.call("sys.ask_missing_info", {"tool_name": "intelligent_house.lamp_adjust", "params": ["appliance_id"]})
    assert fake.calls == [("smart_home.light_set", {"device_id": "l1", "brightness": 5}),
                          ("sys.ask_missing_info", {"tool_name": "smart_home.light_set", "params": ["device_id"]})]
    assert env.get_tool_calls()[0]["name"] == "smart_home.light_set" and env.get_state_hash() == "h"


def test_unknown_renamed_name_is_rejected_not_mapped():
    _, _, mapping = _setup()
    env = RenamedEnv(FakeEnv(), mapping)
    assert not env.validate("smart_home.light_set", {})["ok"]  # real name is not in the renamed catalog


def test_rewrite_and_is_read_hooks_run_on_real_names():
    _, _, mapping = _setup()
    seen = []

    def rewrite(name, args):
        seen.append((name, dict(args)))
        return {**args, "brightness": 7} if name == "smart_home.light_set" else args

    hook = mapping.wrap_rewrite(rewrite)
    out = hook("intelligent_house.lamp_adjust", {"appliance_id": "l1"})
    assert seen == [("smart_home.light_set", {"device_id": "l1"})] and out == {"appliance_id": "l1", "luminance": 7}
    assert mapping.wrap_is_read(lambda n: n == "smart_home.get_status")("intelligent_house.fetch_state")
    assert json.dumps(out)  # plain dict


def test_run_one_probe_maps_calls_to_real_names():
    import importlib.util
    from pathlib import Path

    from lifemate.data import load_catalog, load_split

    spec = importlib.util.spec_from_file_location("run_oracle", Path(__file__).parent.parent / "scripts/run_oracle.py")
    ro = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ro)
    item = next(r for r in load_split("train") if r["id"] == "train_0004")
    catalog = load_catalog("train")
    real_tools = [t for app in item["context"]["installed_apps"].values() for t in app["tools"]]
    shown = []

    def chat(messages, tools, **kw):
        names = [t["function"]["name"] for t in tools]
        shown.append(names)
        if len(shown) > 1:
            return {"content": "xong", "tool_calls": [], "usage": {}}
        target = next(n for n in names if n.endswith("fetch_state") or n.endswith("read_state") or n.endswith("retrieve_info")
                      or (not n.startswith("sys.") and n not in real_tools and "status" not in n))
        return {"content": "", "tool_calls": [{"id": "c0", "name": target, "arguments": "{}"}], "usage": {}}

    sub, trace = ro.run_one(item, "train", catalog, chat, probe_syn=SYN)
    assert any(n not in real_tools and not n.startswith("sys.") for n in shown[0])  # catalog shown renamed
    assert trace["rejected"] == 0 and sub["tool_calls"] and all(c["name"] in real_tools for c in sub["tool_calls"])


def test_probe_table_shares_no_alternative_with_training_table():
    from lifemate.rename_aug import load_synonyms
    tr, pr = load_synonyms("configs/aug/name_synonyms.json"), load_synonyms("configs/aug/probe_synonyms.json")
    assert not [(k, v) for k, vs in pr.items() for v in vs if v in tr.get(k, []) or v == k]
