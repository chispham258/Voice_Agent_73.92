import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))


def test_lerp_state_weights_second_model_by_alpha_and_keeps_dtype():
    torch = pytest.importorskip("torch")
    from merge_models import lerp_state
    a = {"w": torch.tensor([0.0, 4.0], dtype=torch.bfloat16)}
    b = {"w": torch.tensor([2.0, 8.0], dtype=torch.bfloat16)}
    out = lerp_state(a, b, 0.25)
    assert out["w"].dtype == torch.bfloat16
    assert out["w"].tolist() == [0.5, 5.0]


def test_lerp_state_refuses_mismatched_keys():
    torch = pytest.importorskip("torch")
    from merge_models import lerp_state
    with pytest.raises(ValueError):
        lerp_state({"w": torch.zeros(1)}, {"v": torch.zeros(1)}, 0.5)


def test_mean_state_averages_equally_and_keeps_dtype():
    torch = pytest.importorskip("torch")
    from merge_models import mean_state
    states = [{"w": torch.tensor([v], dtype=torch.bfloat16)} for v in (1.0, 2.0, 6.0)]
    out = mean_state(states)
    assert out["w"].dtype == torch.bfloat16 and out["w"].tolist() == [3.0]
    with pytest.raises(ValueError):
        mean_state([{"w": torch.zeros(1)}, {"v": torch.zeros(1)}])
