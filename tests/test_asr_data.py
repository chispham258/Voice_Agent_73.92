import re
from pathlib import Path

from lifemate.asr import user_turns
from lifemate.asr_data import lifemate_utts, normalize_target, write_tsv
from lifemate.data import load_split
from lifemate.splits import load_ids

DEV = set(load_ids(Path("data_splits/dev_ids.txt")))


def test_normalize_numbers_and_punct():
    assert normalize_target("Nạp giúp mình 50 nghìn, nhé.") == "nạp giúp mình năm mươi nghìn nhé"
    assert normalize_target("Tắt đèn tầng 2 dùm chị") == "tắt đèn tầng hai dùm chị"
    assert normalize_target("số 0905036037") == "số không chín không năm không ba sáu không ba bảy"
    assert normalize_target("Nhắn SMS cho Lan") == "nhắn sms cho lan"


def test_normalize_percent_and_time():
    assert normalize_target("Giảm 20% nhé") == "giảm hai mươi phần trăm nhé"
    assert normalize_target("Hẹn 7:30 sáng") == "hẹn bảy giờ ba mươi phút sáng"


def test_normalize_idempotent_on_all_train_refs():
    for r in load_split("train"):
        for _, _, ref in user_turns(r, "train"):
            n = normalize_target(ref)
            assert n == normalize_target(n) and not re.search(r"[\d.,!?;:%]", n), (ref, n)


def test_no_dev_leak_including_history_turns():
    utts = lifemate_utts("train", None, exclude=DEV)
    assert len(utts) == 4057
    assert not any(u.key.split("__")[0] in DEV or u.wav.parent.name in DEV for u in utts)


def test_dev_manifest_is_979_turns():
    assert len(lifemate_utts("train", DEV, exclude=set())) == 979


def test_write_tsv(tmp_path):
    utts = lifemate_utts("train", {"train_0008"}, exclude=set())
    p = tmp_path / "data.tsv"
    write_tsv(utts, p)
    lines = p.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "key\twav\ttxt" and len(lines) == 1 + len(utts)
    key, wav, txt = lines[1].split("\t")
    assert key == "train_0008__u1" and Path(wav).is_absolute() and Path(wav).exists() and txt == txt.lower()
