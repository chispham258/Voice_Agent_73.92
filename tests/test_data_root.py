import importlib
from pathlib import Path


def test_data_root_env_override(monkeypatch, tmp_path):
    import lifemate.data as d
    monkeypatch.setenv("LIFEMATE_DATA_ROOT", str(tmp_path))
    try:
        assert importlib.reload(d).ROOT == tmp_path
    finally:
        monkeypatch.delenv("LIFEMATE_DATA_ROOT")
        importlib.reload(d)


def test_data_root_default_is_repo_data():
    import lifemate.data as d
    assert d.ROOT == Path(d.__file__).resolve().parent.parent / "data" / "train+public_test"
