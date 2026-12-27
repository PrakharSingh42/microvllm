from microvllm.baseline import greedy_generate
from microvllm.engine import Engine

PROMPTS = ["The capital of France is", "def fibonacci(n):", "Once upon a time in a distant land",
           "Explain gravity in one sentence:", "1, 2, 3, 4,", "The mitochondria is"]


def run(engine):
    while engine.has_work():
        engine.step()


def test_batched_paged_equals_baseline(model32, tok):
    ids = [tok.encode(p).ids for p in PROMPTS]
    want = [greedy_generate(model32, i, 24) for i in ids]
    eng = Engine(model32, num_blocks=256, block_size=16, max_batch=8)
    reqs = [eng.add_request(i, 24) for i in ids]
    run(eng)
    assert [r.generated for r in reqs] == want


def test_staggered_arrivals(model32, tok):
    ids = [tok.encode(p).ids for p in PROMPTS]
    want = [greedy_generate(model32, i, 20) for i in ids]
    eng = Engine(model32, num_blocks=256, block_size=8, max_batch=3)
    reqs = []
    for i in ids:                       # a new request arrives every 2 steps
        reqs.append(eng.add_request(i, 20))
        eng.step(); eng.step()
    run(eng)
    assert [r.generated for r in reqs] == want


def test_preemption_preserves_output_and_frees_memory(model32, tok):
    ids = [tok.encode(p).ids for p in PROMPTS]
    want = [greedy_generate(model32, i, 30) for i in ids]
    eng = Engine(model32, num_blocks=14, block_size=4, max_batch=6)   # far too small on purpose
    reqs = [eng.add_request(i, 30) for i in ids]
    run(eng)
    assert eng.stats["preemptions"] > 0
    assert [r.generated for r in reqs] == want
    assert eng.cache.alloc.used == 0    # every block returned
