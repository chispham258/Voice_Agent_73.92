import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from augment_rename import check_record  # noqa: E402
from test_rename_aug import REC, _call  # noqa: E402


def test_check_record_flags_unknown_call_and_arg():
    assert check_record(REC) == []
    bad = {**REC, "messages": REC["messages"] + [_call(9, "smart_home.nope", {}),
                                                  _call(10, "smart_home.light_set", {"device_id": "x", "color": "red"})]}
    probs = check_record(bad)
    assert len(probs) == 2 and "smart_home.nope" in probs[0] and "color" in probs[1]
