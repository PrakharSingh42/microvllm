"""Benchmark: sequential baseline vs continuous-batching engine at several concurrencies."""
import argparse, glob, pathlib, statistics, sys, time
import mlx.core as mx
from tokenizers import Tokenizer
from microvllm.model import load_model
from microvllm.baseline import greedy_generate
from microvllm.engine import Engine

MODEL = glob.glob(str(pathlib.Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/*"))[0]
BASE = ["Explain how a hash table works.", "Write a haiku about the sea.", "What is the capital of Japan?",
        "List three uses of Python.", "Describe photosynthesis briefly.", "Why is the sky blue?",
        "Give me a recipe for pancakes.", "What is a neural network?"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", type=int, default=64)
    ap.add_argument("--conc", type=int, nargs="+", default=[1, 4, 16])
    a = ap.parse_args()
    tok = Tokenizer.from_file(MODEL + "/tokenizer.json")
    model = load_model(MODEL)
    cfg = model.cfg
    kv_per_tok = 2 * cfg.layers * cfg.kv_heads * cfg.head_dim * 2
    greedy_generate(model, tok.encode("warmup").ids, 4)                       # compile/warm
    print(f"KV cost: {kv_per_tok/1024:.1f} KB/token | gen {a.new} tokens/request\n")
    print(f"{'conc':>4} {'mode':<10} {'tok/s':>8} {'speedup':>8} {'TTFT p50 ms':>12} {'wall s':>7} {'peak KV MB':>11}")
    for n in a.conc:
        prompts = [tok.encode(BASE[i % len(BASE)]).ids for i in range(n)]
        t0 = time.perf_counter(); ttft = []
        for p in prompts:                                   # sequential baseline: finish one before the next
            s = time.perf_counter()
            greedy_generate(model, p, a.new)
            ttft.append(time.perf_counter() - t0)           # request waited for everyone before it
        wall_b = time.perf_counter() - t0
        tps_b = n * a.new / wall_b
        # contiguous allocation must reserve prompt+max_new per request up front
        resv = sum(len(p) + a.new for p in prompts) * kv_per_tok / 2**20
        print(f"{n:>4} {'sequential':<10} {tps_b:>8.1f} {'1.00x':>8} {statistics.median(ttft)*1e3:>12.0f} {wall_b:>7.2f} {resv:>11.1f}")
        eng = Engine(model, num_blocks=1024, block_size=16, max_batch=16)
        t0 = time.perf_counter()
        reqs = [eng.add_request(p, a.new) for p in prompts]
        while eng.has_work(): eng.step()
        wall = time.perf_counter() - t0
        tt = [r.t_first - t0 for r in reqs]
        peak = eng.stats["peak_blocks"] * eng.cache.bytes_per_block / 2**20
        print(f"{n:>4} {'continuous':<10} {n*a.new/wall:>8.1f} {n*a.new/wall/tps_b:>7.2f}x {statistics.median(tt)*1e3:>12.0f} {wall:>7.2f} {peak:>11.1f}")

main()
