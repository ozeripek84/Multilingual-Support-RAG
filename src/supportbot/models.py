"""The two small ONNX models: multilingual embeddings and translation into English. No PyTorch."""

import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from sentencepiece import SentencePieceProcessor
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
            "source.spm",
            "vocab.json",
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
        self.session = _session(model)
        self.inputs = {i.name for i in self.session.get_inputs()}

    def encode(self, texts: list[str], kind: str) -> np.ndarray:
        """Unit vectors. E5 was trained with the prefixes "query: " and "passage: ".

        One text at a time on purpose: the int8 model scales its numbers per batch, so in a batch
        the vector of a text would depend on its neighbours.
        """
        vectors = []
        for text in texts:
            ids = np.array([self.tokenizer.encode(f"{kind}: {text}").ids], dtype=np.int64)
            feed = {
                "input_ids": ids,
                "attention_mask": np.ones_like(ids),
                "token_type_ids": np.zeros_like(ids),
            }
            hidden = self.session.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0]
            mean = hidden[0].mean(0)
            vectors.append(mean / np.linalg.norm(mean))
        return np.array(vectors, dtype=np.float32)


class Translator:
    """A Marian model with its published settings: beam search of width 6, one sentence at a time.

    Questions are short, so no key-value cache is needed. The repository also has a tokenizer.json,
    but that one mixes the pieces of both languages and splits many questions in the wrong places.
    """

    START, END = 64171, 0  # START is also the padding token
    BEAMS = 6

    def __init__(self) -> None:
        pieces, vocabulary, encoder, decoder = fetch(TRANSLATOR)
        self.pieces = SentencePieceProcessor(model_file=pieces)
        self.ids = json.loads(Path(vocabulary).read_text(encoding="utf-8"))
        self.names = {i: piece for piece, i in self.ids.items()}
        self.encoder, self.decoder = _session(encoder), _session(decoder)

    def to_english(self, text: str) -> str:
        return " ".join(self._sentence(s) for s in re.split(r"(?<=[.!?])\s+", text.strip()))

    def _sentence(self, text: str, max_tokens: int = 100) -> str:
        pieces = self.pieces.encode(text, out_type=str)
        ids = np.array([[self.ids.get(p, self.ids["<unk>"]) for p in pieces] + [self.END]])
        mask = np.ones_like(ids)
        hidden = self.encoder.run(None, {"input_ids": ids, "attention_mask": mask})[0]
        beams, finished = [(0.0, [self.START])], []
        while len(finished) < self.BEAMS and len(beams[0][1]) < max_tokens:
            n = len(beams)
            feed = {
                "input_ids": np.array([tokens for _, tokens in beams]),
                "encoder_attention_mask": np.repeat(mask, n, 0),
                "encoder_hidden_states": np.repeat(hidden, n, 0),
            }
            logits = self.decoder.run(["logits"], feed)[0][:, -1]
            logits[:, self.START] = -np.inf
            logits -= logits.max(1, keepdims=True)
            logits -= np.log(np.exp(logits).sum(1, keepdims=True))
            options = [
                (score + float(row[i]), [*tokens, int(i)])
                for (score, tokens), row in zip(beams, logits, strict=True)
                for i in np.argpartition(-row, self.BEAMS)[: self.BEAMS]
            ]
            beams = []
            for score, tokens in sorted(options, reverse=True):
                if tokens[-1] == self.END:
                    finished.append((score / (len(tokens) - 1), tokens[:-1]))
                else:
                    beams.append((score, tokens))
                if len(beams) == self.BEAMS:
                    break
        best = max(finished or beams)[1]
        return "".join(self.names[i] for i in best[1:]).replace("▁", " ").strip()


@lru_cache(maxsize=1)
def embedder() -> Embedder:
    return Embedder()


@lru_cache(maxsize=1)
def translator() -> Translator:
    return Translator()
