"""Speculative decoding benchmark: 1.5B target alone vs 0.5B-draft + 1.5B-target."""
import glob, pathlib, time
from tokenizers import Tokenizer
from microvllm.model import load_model
from microvllm.baseline import greedy_generate
from microvllm.speculative import speculative_generate

H = pathlib.Path.home() / ".cache/huggingface/hub"
small = glob.glob(str(H / "models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/*"))[0]
big = glob.glob(str(H / "models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/*"))[0]
tok = Tokenizer.from_file(small + "/tokenizer.json")
T, D = load_model(big), load_model(small)
N = 96
prompts = {"code": "def quicksort(arr):", "prose": "Write a short story about a lighthouse keeper.",
           "facts": "List the planets of the solar system in order from the sun:"}
greedy_generate(T, tok.encode("hi").ids, 4); speculative_generate(T, D, tok.encode("hi").ids, 4, k=2)
print(f"{'task':<6} {'mode':<10} {'tok/s':>7} {'speedup':>8} {'accept%':>8} {'tok/target pass':>16} {'identical':>10}")
for name, p in prompts.items():
    ids = tok.encode(p).ids
    t = time.perf_counter(); ref = greedy_generate(T, ids, N); base = N / (time.perf_counter() - t)
    print(f"{name:<6} {'target':<10} {base:>7.1f} {'1.00x':>8}")
    for k in (2, 4, 6):
        out, st = speculative_generate(T, D, ids, N, k=k)
        tps = len(out) / st["seconds"]
        print(f"{name:<6} {'spec k='+str(k):<10} {tps:>7.1f} {tps/base:>7.2f}x {100*st['accepted']/max(1,st['proposed']):>7.0f}% "
              f"{len(out)/st['target_passes']:>16.2f} {str(out==ref):>10}")
