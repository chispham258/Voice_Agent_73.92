from lifemate.data import fuzzy_args, load_catalog, load_split, tool_env


def test_load_train_count():
    assert len(load_split("train")) == 1545


def test_load_public_count():
    assert len(load_split("public_test")) == 634


def test_fuzzy_args_train():
    fz = fuzzy_args(load_catalog("train"))
    assert ("sms.send", "content") in fz and ("sms.send", "contact_id") not in fz


def test_tool_env_runs():
    assert tool_env("train", "train_0001").validate("smart_home.light_set", {"power": "off"})["ok"] is False


def test_tool_env_uses_split_package():
    # both splits ship a package named zaic_tools with different apps; each env must use its own split's code
    tr = tool_env("train", "train_0001")
    pt = tool_env("public_test", "public_0002")
    assert type(tr).__module__ != type(pt).__module__ or type(tr) is not type(pt)
    assert "public_test" in type(pt).__init__.__code__.co_filename
    assert "/train/" in type(tr).__init__.__code__.co_filename


def test_load_toolenv_returns_the_factory_tool_env_calls():
    from lifemate.data import ROOT, load_toolenv
    env = load_toolenv("train")("train", "train_0001", root=ROOT)  # ToolEnv is not a type here: only its use is checkable
    assert env.get_tool_calls() == []
