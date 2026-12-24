"""The two small ONNX models: multilingual embeddings and translation into English. No PyTorch."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from supportbot import config

# Repository -> (pinned revision, files). About 250 MB together.
EMBEDDER = "Xenova/multilingual-e5-small"
TRANSLATOR = "Xenova/opus-mt-mul-en"
FILES = {
    EMBEDDER: (
        "761b726dd34fb83930e26aab4e9ac3899aa1fa78",
        ["tokenizer.json", "onnx/model_int8.onnx"],
    ),
    TRANSLATOR: (
        "72a05e47cee89c718a9db4dc70d02fef3bc39de8",
        [
            "tokenizer.json",
            "onnx/encoder_model_quantized.onnx",
            "onnx/decoder_model_quantized.onnx",
        ],
    ),
}


def fetch(repo: str) -> list[str]:
    """Local paths of the model files, downloaded on first use."""
    revision, names = FILES[repo]
    folder = config.MODELS_DIR / repo.split("/")[1]
    if all((folder / name).exists() for name in names):
        return [str(folder / name) for name in names]
    return [hf_hub_download(repo, n, revision=revision, local_dir=folder) for n in names]


def _session(path: str) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.enable_cpu_mem_arena = False  # keeps memory low on small machines
    return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])


class Embedder:
    def __init__(self) -> None:
        tokenizer, model = fetch(EMBEDDER)
        self.tokenizer = Tokenizer.from_file(tokenizer)
        self.tokenizer.enable_truncation(512)
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        self.session = _session(model)
        self.inputs = {i.name for i in self.session.get_inputs()}

    def encode(self, texts: list[str], kind: str) -> np.ndarray:
        """Unit vectors. E5 was trained with the prefixes "query: " and "passage: "."""
        vectors = []
        for start in range(0, len(texts), 16):
            batch = self.tokenizer.encode_batch([f"{kind}: {t}" for t in texts[start : start + 16]])
            ids = np.array([e.ids for e in batch], dtype=np.int64)
            mask = np.array([e.attention_mask for e in batch], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
            hidden = self.session.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0]
            pooled = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
            vectors.append(pooled / np.linalg.norm(pooled, axis=1, keepdims=True))
        return np.concatenate(vectors).astype(np.float32)


class Translator:
    """Greedy decoding of a Marian model. Questions are short, so no key-value cache is needed."""

    START = 64171  # decoder start = padding token
    END = 0

    def __init__(self) -> None:
        tokenizer, encoder, decoder = fetch(TRANSLATOR)
        # The published file has an empty normalizer that the tokenizers library cannot load.
        settings = json.loads(Path(tokenizer).read_text())
        settings["normalizer"] = None
        self.tokenizer = Tokenizer.from_str(json.dumps(settings))
        self.encoder, self.decoder = _session(encoder), _session(decoder)

    def to_english(self, text: str, max_tokens: int = 128) -> str:
        encoded = self.tokenizer.encode(text)
        ids = np.array([encoded.ids], dtype=np.int64)
        mask = np.ones_like(ids)
        hidden = self.encoder.run(None, {"input_ids": ids, "attention_mask": mask})[0]
        output = [self.START]
        while len(output) < max_tokens:
            logits = self.decoder.run(
                ["logits"],
                {
                    "input_ids": np.array([output], dtype=np.int64),
                    "encoder_attention_mask": mask,
                    "encoder_hidden_states": hidden,
                },
            )[0][0, -1]
            logits[self.START] = -np.inf
            token = int(logits.argmax())
            if token == self.END:
                break
            output.append(token)
        return self.tokenizer.decode(output[1:], skip_special_tokens=True).strip()


@lru_cache(maxsize=1)
def embedder() -> Embedder:
    return Embedder()


@lru_cache(maxsize=1)
def translator() -> Translator:
    return Translator()
