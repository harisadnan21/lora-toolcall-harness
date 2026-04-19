"""Synthetic data generator: determinism, validity, distribution sanity."""

from collections import Counter

from loraharness.data.load import example_to_sft_record
from loraharness.data.synth import CaseWeights, generate_dataset, load_jsonl, save_jsonl, split


def test_generator_is_deterministic():
    a = generate_dataset(n=50, seed=1)
    b = generate_dataset(n=50, seed=1)
    assert [ex.model_dump(mode="json") for ex in a] == [ex.model_dump(mode="json") for ex in b]


def test_generator_varies_with_seed():
    a = generate_dataset(n=50, seed=1)
    b = generate_dataset(n=50, seed=2)
    assert a != b


def test_every_example_validates():
    # The generator emits Example Pydantic models — constructing them is the
    # validation. If anything malformed slipped in, generate_dataset would raise.
    dataset = generate_dataset(n=200, seed=42)
    assert len(dataset) == 200
    for ex in dataset:
        # Exactly one expected outcome set per example.
        has_call = ex.expected_tool_call is not None
        has_refuse = ex.expected_refusal
        has_no_tool = ex.expected_no_tool
        assert sum([has_call, has_refuse, has_no_tool]) == 1, ex.id


def test_weights_approximately_respected():
    n = 2000
    weights = CaseWeights(call=0.7, refuse=0.1, chat=0.1, clarify=0.1)
    ds = generate_dataset(n=n, seed=0, weights=weights)
    kinds = Counter()
    for ex in ds:
        if ex.expected_tool_call is not None:
            kinds["call"] += 1
        elif ex.expected_refusal:
            kinds["refuse"] += 1
        else:
            # chat + clarify both land on expected_no_tool; we can't distinguish
            # here without a tag, so fold together
            kinds["other"] += 1
    # ±5pp slack on 2000 samples is plenty
    assert abs(kinds["call"] / n - 0.7) < 0.05
    assert abs(kinds["refuse"] / n - 0.1) < 0.05


def test_split_is_disjoint():
    ds = generate_dataset(n=100, seed=0)
    tr, va = split(ds, val_frac=0.2, seed=0)
    assert len(tr) + len(va) == len(ds)
    assert set(ex.id for ex in tr) & set(ex.id for ex in va) == set()


def test_roundtrip_jsonl(tmp_path):
    ds = generate_dataset(n=20, seed=0)
    p = tmp_path / "ds.jsonl"
    save_jsonl(ds, p)
    reloaded = load_jsonl(p)
    assert len(reloaded) == 20
    assert reloaded[0].id == ds[0].id


def test_sft_record_has_assistant_target():
    ds = generate_dataset(n=30, seed=0)
    for ex in ds:
        rec = example_to_sft_record(ex)
        assert rec["messages"][-1]["role"] == "assistant"
        assert isinstance(rec["messages"][-1]["content"], str)
        assert rec["messages"][-1]["content"]  # non-empty
