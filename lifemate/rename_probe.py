"""Overfit probe 1: run the agent on a renamed catalog (synonym app/tool/arg names) and map every call back to the real
names before it reaches the env, so the submission, state hash and scorer are unchanged.

A model that reads the schema should lose little; a model that memorised train names loses a lot. The probe table
(configs/aug/probe_synonyms.json) shares no alternative with the T2 training table, so v3 is not favoured by having
trained on these exact names. Read rules and write policy keep working on real names (wrap_rewrite / wrap_is_read).
Env error texts and tool results are not renamed (they rarely name tools; known small leak).
"""
import random

from lifemate.rename_aug import rename_record

ASK = "sys.ask_missing_info"


class Mapping:
    def __init__(self, tools_real: list[dict], tmap: dict[str, str], amap: dict[str, str]):
        self.to_real_tool = {}
        self.arg_new = {}  # real tool -> {real arg: new arg}
        for t in tools_real:
            real = t["function"]["name"]
            self.to_real_tool[tmap.get(real, real)] = real
            props = t["function"]["parameters"].get("properties", {})
            self.arg_new[real] = {a: amap.get(a, a) for a in props} if not real.startswith("sys.") else {a: a for a in props}
        self.arg_real = {r: {n: a for a, n in m.items()} for r, m in self.arg_new.items()}
        self.tmap, self.amap = tmap, amap

    def known(self, name: str) -> bool:
        return name in self.to_real_tool

    def to_real(self, name: str, args: dict) -> tuple[str, dict]:
        real = self.to_real_tool.get(name, name)
        if real == ASK and isinstance(args, dict):
            out = dict(args)
            if "tool_name" in out:
                out["tool_name"] = self.to_real_tool.get(out["tool_name"], out["tool_name"])
                inv = self.arg_real.get(out["tool_name"], {})
                if isinstance(out.get("params"), list):
                    out["params"] = [inv.get(p, p) for p in out["params"]]
            return real, out
        inv = self.arg_real.get(real, {})
        return real, {inv.get(k, k): v for k, v in args.items()} if isinstance(args, dict) else args

    def args_to_new(self, real: str, args: dict) -> dict:
        if real == ASK or not isinstance(args, dict):
            return args
        fwd = self.arg_new.get(real, {})
        return {fwd.get(k, k): v for k, v in args.items()}

    def wrap_rewrite(self, fn):
        if fn is None:
            return None

        def hook(name, args):
            real, ra = self.to_real(name, args)
            return self.args_to_new(real, fn(real, ra))
        return hook

    def wrap_is_read(self, fn):
        return None if fn is None else (lambda name: fn(self.to_real_tool.get(name, name)))


class RenamedEnv:
    """ToolEnv facade for the renamed catalog: names outside it are rejected, known ones are translated to real names."""

    def __init__(self, env, mapping: Mapping):
        self.env, self.m = env, mapping

    def validate(self, name, args):
        if not self.m.known(name):
            return {"ok": False, "error": f"Tool không tồn tại: {name}"}
        return self.env.validate(*self.m.to_real(name, args))

    def call(self, name, args):
        return self.env.call(*self.m.to_real(name, args))

    def get_tool_calls(self):
        return self.env.get_tool_calls()

    def get_state_hash(self):
        return self.env.get_state_hash()


def probe_setup(messages: list[dict], tools: list[dict], syn: dict, seed: int) -> tuple[list[dict], list[dict], Mapping]:
    rec, tmap, amap = rename_record({"id": "", "variant": "", "tools": tools, "messages": messages}, syn, random.Random(seed))
    return rec["messages"], rec["tools"], Mapping(tools, tmap, amap)
