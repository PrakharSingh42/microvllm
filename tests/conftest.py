import glob, sys, pathlib
import pytest
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
MODEL = glob.glob(str(pathlib.Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/*"))[0]

@pytest.fixture(scope="session")
def model():
    from microvllm.model import load_model
    return load_model(MODEL)

@pytest.fixture(scope="session")
def tok():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(MODEL + "/tokenizer.json")


@pytest.fixture(scope="session")
def model32():
    """fp32 weights: removes bf16 batch-shape rounding noise so tests can demand EXACT equality."""
    import mlx.core as mx
    from microvllm.model import load_model
    return load_model(MODEL, mx.float32)


BIG = glob.glob(str(pathlib.Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/*"))[0]

@pytest.fixture(scope="session")
def big32():
    import mlx.core as mx
    from microvllm.model import load_model
    return load_model(BIG, mx.float32)
