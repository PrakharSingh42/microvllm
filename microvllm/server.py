"""OpenAI-style streaming endpoint. One background thread owns the engine and steps it
continuously; HTTP handlers only enqueue requests and read their token streams."""
import asyncio, glob, json, pathlib, threading, time
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from tokenizers import Tokenizer
from .engine import Engine
from .model import load_model

MODEL = glob.glob(str(pathlib.Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/*"))[0]
app = FastAPI()
tok = Tokenizer.from_file(MODEL + "/tokenizer.json")
engine = None            # built ON the engine thread: MLX GPU streams are thread-local
ready = threading.Event()
lock = threading.Lock()
streams: dict[int, tuple[asyncio.Queue, asyncio.AbstractEventLoop]] = {}
EOS = tok.token_to_id("<|im_end|>")


def loop():
    global engine
    engine = Engine(load_model(MODEL), num_blocks=2048, block_size=16, max_batch=16)
    ready.set()
    while True:
        with lock:
            busy = engine.has_work()
            events = engine.step() if busy else []
        for r, t in events:
            q, lp = streams.get(r.rid, (None, None))
            if q: lp.call_soon_threadsafe(q.put_nowait, t)
        for r in [r for r in engine.finished if r.rid in streams]:
            q, lp = streams.pop(r.rid); lp.call_soon_threadsafe(q.put_nowait, None)
        if not busy: time.sleep(0.005)


threading.Thread(target=loop, daemon=True).start()


class Req(BaseModel):
    prompt: str
    max_tokens: int = 128
    temperature: float = 0.0


@app.post("/v1/completions")
async def completions(req: Req):
    ready.wait()
    q, lp = asyncio.Queue(), asyncio.get_running_loop()
    prompt = f"<|im_start|>user\n{req.prompt}<|im_end|>\n<|im_start|>assistant\n"
    with lock:
        r = engine.add_request(tok.encode(prompt).ids, req.max_tokens, req.temperature, EOS)
        streams[r.rid] = (q, lp)

    async def gen():
        ids = []
        while (t := await q.get()) is not None:
            ids.append(t)
            yield f"data: {json.dumps({'text': tok.decode(ids[-1:]) , 'token': t})}\n\n"
        yield "data: [DONE]\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream")


@app.get("/stats")
def stats():
    ready.wait()
    return {**engine.stats, "running": len(engine.running), "waiting": len(engine.waiting),
            "blocks_used": engine.cache.alloc.used}
