from lifemate.sft_mask import assistant_spans, to_template_messages


def fake_render(msgs, gen=False):
    s = "".join(f"<{m['role']}>{m.get('content', '')}{m.get('reasoning_content', '')}</>" for m in msgs)
    return s + ("<assistant>" if gen else "")


MSGS = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"},
        {"role": "assistant", "content": "A1", "reasoning_content": ""}, {"role": "tool", "content": "T"},
        {"role": "assistant", "content": "A2", "reasoning_content": "r"}]


def test_spans_cover_only_trainable_assistant_turns():
    full = fake_render(MSGS)
    spans = assistant_spans(fake_render, MSGS, train_from=2)
    assert [full[a:b] for a, b in spans] == ["A1</>", "A2r</>"]


def test_spans_skip_history_assistant():
    msgs = [MSGS[0], {"role": "user", "content": "u0"}, {"role": "assistant", "content": "H"}] + MSGS[1:]
    full = fake_render(msgs)
    assert all("H" not in full[a:b] for a, b in assistant_spans(fake_render, msgs, train_from=4))


def test_non_prefix_template_returns_none():
    bad = lambda msgs, gen=False: fake_render(list(reversed(msgs)), gen)  # noqa: E731
    assert assistant_spans(bad, MSGS, train_from=2) is None


def test_to_template_messages_maps_reasoning():
    out = to_template_messages([{"role": "assistant", "content": "x", "reasoning": "r",
                                 "tool_calls": [{"id": "a", "type": "function", "function": {"name": "n", "arguments": '{"k": 1}'}}]}])
    assert out[0]["reasoning_content"] == "r" and "reasoning" not in out[0]
    assert out[0]["tool_calls"][0]["function"]["arguments"] == {"k": 1}  # HF templates iterate a mapping


def test_encode_masks_prompt_tokens():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("train_sft", Path(__file__).parent.parent / "scripts" / "train_sft.py")
    ts = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ts)

    class Tok:
        def apply_chat_template(self, ms, tools=None, tokenize=False, add_generation_prompt=False, enable_thinking=True):
            return fake_render(ms, add_generation_prompt)

        def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
            return {"input_ids": [ord(c) for c in text], "offset_mapping": [(i, i + 1) for i in range(len(text))]}

    ex = {"messages": [dict(m, reasoning=m.pop("reasoning_content", None)) if m["role"] == "assistant" else m for m in [dict(x) for x in MSGS]],
          "tools": [], "variant": "zeroshot_cot", "train_from": 2}
    out = ts.encode(Tok(), ex, max_len=10_000)
    text = "".join(chr(t) for t in out["labels"] if t != -100)
    assert text == "A1</>A2r</>"
    assert ts.encode(Tok(), ex, max_len=5) is None


def test_keep_positions_predict_labelled_tokens():
    from lifemate.sft_mask import keep_positions
    # token p is predicted from position p-1; position 0 has no predecessor
    assert keep_positions([-100, -100, 7, 8, -100, 9]) == [1, 2, 4]
    assert keep_positions([5, -100]) == []
