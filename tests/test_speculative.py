import pytest
from microvllm.baseline import greedy_generate
from microvllm.speculative import speculative_generate

PROMPTS = ["The capital of France is", "def fibonacci(n):", "Once upon a time in a distant land"]


@pytest.mark.parametrize("k", [1, 3, 6])
def test_speculative_output_identical_to_target_alone(big32, model32, tok, k):
    for p in PROMPTS:
        ids = tok.encode(p).ids
        want = greedy_generate(big32, ids, 30)
        got, st = speculative_generate(big32, model32, ids, 30, k=k)
        assert got == want, (p, k)
        assert st["target_passes"] <= 30          # never more passes than plain decoding


def test_perfect_draft_accepts_everything(big32, tok):
    """Draft == target: every proposal must be accepted (sanity check on rollback bookkeeping)."""
    ids = tok.encode("The capital of France is").ids
    got, st = speculative_generate(big32, big32, ids, 24, k=4)
    assert got == greedy_generate(big32, ids, 24)
    assert st["accepted"] == st["proposed"]
