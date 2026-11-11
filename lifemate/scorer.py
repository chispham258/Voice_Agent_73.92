"""Local re-implementation of the LifeMate scoring formula (overview/evaluation.md).

Assumptions where the spec is silent (see knowledge/competition.md):
- token-F1 is SQuAD-style: multiset of whitespace tokens after NFC + lowercase; F1("", "") = 1.
- Arguments are compared over the union of keys; a fuzzy key missing on one side counts as "".
- "Identical" is == on JSON values, with bool never equal to int.
- Calls are paired by maximum bipartite matching.
"""
import unicodedata
from collections import Counter

from lifemate.data import fuzzy_args, load_catalog, tool_env

FUZZY_THRESHOLD = 0.6


def _tokens(s) -> list[str]:
    return unicodedata.normalize("NFC", "" if s is None else str(s)).lower().split()


def token_f1(a, b) -> float:
    ta, tb = _tokens(a), _tokens(b)
    if not ta and not tb:
        return 1.0
    common = sum((Counter(ta) & Counter(tb)).values())
    if common == 0:
        return 0.0
    p, r = common / len(ta), common / len(tb)
    return 2 * p * r / (p + r)


def _identical(a, b) -> bool:
    return isinstance(a, bool) == isinstance(b, bool) and a == b


def calls_match(sub: dict, gold: dict, fuzzy: set[tuple[str, str]]) -> bool:
    name = gold.get("name")
    if sub.get("name") != name:
        return False
    sa, ga = sub.get("arguments") or {}, gold.get("arguments") or {}
    for k in sa.keys() | ga.keys():
        if (name, k) in fuzzy:
            if token_f1(sa.get(k), ga.get(k)) <= FUZZY_THRESHOLD:
                return False
        elif k not in sa or k not in ga or not _identical(sa[k], ga[k]):
            return False
    return True


def count_matches(subs: list[dict], golds: list[dict], fuzzy: set[tuple[str, str]]) -> int:
    """Maximum bipartite matching (Kuhn's augmenting paths); each call matches at most one call."""
    adj = [[j for j, g in enumerate(golds) if calls_match(s, g, fuzzy)] for s in subs]
    owner = [-1] * len(golds)  # gold index -> sub index

    def augment(i, seen):
        for j in adj[i]:
            if j not in seen:
                seen.add(j)
                if owner[j] == -1 or augment(owner[j], seen):
                    owner[j] = i
                    return True
        return False

    return sum(augment(i, set()) for i in range(len(subs)))


def sample_score(subs: list[dict], golds: list[dict], hash_ok: bool, fuzzy: set[tuple[str, str]]) -> float:
    if not golds:
        return 1.0 if not subs else 0.0
    m = count_matches(subs, golds, fuzzy)
    if not hash_ok or m == 0:
        return 0.0
    p, r = m / len(subs), m / len(golds)  # len(subs) = M + U
    return 2 * p * r / (p + r)


def replay_hash(split: str, sample_id: str, calls: list[dict]) -> str:
    """Hash the organisers get: replay the calls in order on a fresh ToolEnv of the sample."""
    env = tool_env(split, sample_id)
    for c in calls:
        env.call(c.get("name", ""), c.get("arguments") or {})
    return env.get_state_hash()


def gold_kind(calls: list[dict]) -> str:
    if not calls:
        return "empty"
    return "ask" if any(c.get("name") == "sys.ask_missing_info" for c in calls) else "act"


def score_submission(sub_rows: list[dict], gold_rows: list[dict], split: str) -> dict:
    """Score a submission against labelled rows; N = number of gold rows (missing ids score 0)."""
    fuzzy = fuzzy_args(load_catalog(split))
    subs = {s["id"]: s for s in sub_rows}
    per = []
    for g in gold_rows:
        gold = g["label"]["tool_calls"]
        s = subs.get(g["id"])
        calls = (s or {}).get("tool_calls") or []
        sub_hash = replay_hash(split, g["id"], calls)
        hash_ok = s is not None and sub_hash == replay_hash(split, g["id"], gold)
        m = count_matches(calls, gold, fuzzy)
        per.append({"id": g["id"], "kind": gold_kind(gold),
                    "score": sample_score(calls, gold, hash_ok, fuzzy) if s is not None else 0.0,
                    "hash_ok": hash_ok, "M": m, "U": len(calls) - m, "G": len(gold),
                    "hash_mismatch_vs_submitted": s is not None and s.get("state_hash") != sub_hash})
    n = len(per)
    return {"score": 100 * sum(p["score"] for p in per) / n if n else 0.0, "n": n, "per_sample": per}
