"""Read Llama 3.2 1B Instruct from a GGUF file and run it with every step in view.

LM Studio doesn't show attention or internal vectors, so this is a small, slow, readable
version of the model. Set LLAMA_GGUF to the path of an 8-bit (Q8_0) GGUF file, or keep the
file in LM Studio's default models folder and it will be found.
"""
import math
import os
import re
import struct
from pathlib import Path

import numpy as np
import torch

torch.set_grad_enabled(False)

SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
Q8_0, F16, F32 = 8, 1, 0


def find_file():
    if os.environ.get("LLAMA_GGUF"):
        return Path(os.environ["LLAMA_GGUF"])
    found = list((Path.home() / ".lmstudio" / "models").rglob("llama-3.2-1b-instruct-q8_0.gguf"))
    if not found:
        raise SystemExit("Llama 3.2 1B Instruct (Q8_0 GGUF) not found. Set LLAMA_GGUF to its path.")
    return found[0]


class GGUF:
    """The parts of the GGUF format needed here: metadata, plus tensors on demand."""

    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            read = lambda code: struct.unpack("<" + code, f.read(struct.calcsize("<" + code)))[0]
            string = lambda: f.read(read("Q")).decode("utf-8", "replace")

            def value(kind):
                if kind == 8:
                    return string()
                if kind == 9:
                    item, count = read("I"), read("Q")
                    return [value(item) for _ in range(count)]
                return read(SCALARS[kind])

            assert f.read(4) == b"GGUF"
            read("I")  # format version
            n_tensors, n_meta = read("Q"), read("Q")
            self.meta = {}
            for _ in range(n_meta):
                key = string()
                self.meta[key] = value(read("I"))
            self.tensors = {}
            for _ in range(n_tensors):
                name = string()
                shape = [read("Q") for _ in range(read("I"))]
                self.tensors[name] = (shape, read("I"), read("Q"))
            align = self.meta.get("general.alignment", 32)
            self.start = (f.tell() + align - 1) // align * align

    def load(self, name):
        shape, kind, offset = self.tensors[name]
        count, where = int(np.prod(shape)), self.start + offset
        if kind == Q8_0:  # blocks of 32: one 16-bit scale, then 32 signed bytes
            raw = np.fromfile(self.path, np.uint8, count // 32 * 34, offset=where).reshape(-1, 34)
            scale = raw[:, :2].copy().view("<f2").astype("f4")
            data = raw[:, 2:].view("i1").astype("f4") * scale
        elif kind == F16:
            data = np.fromfile(self.path, "<f2", count, offset=where).astype("f4")
        elif kind == F32:
            data = np.fromfile(self.path, "<f4", count, offset=where)
        else:
            raise SystemExit(f"{name} isn't in a supported format. Use the Q8_0 version of the model.")
        return torch.from_numpy(data.reshape(shape[::-1]).copy())


class Tokens:
    """The vocabulary, with simple longest-match splitting.

    This isn't Llama's real tokenizer, but it gives whole-word tokens for the plain sentences here.
    """

    def __init__(self, meta):
        raw = meta["tokenizer.ggml.tokens"]
        self.text = [t.replace("\u0120", " ").replace("\u010a", "\n") for t in raw]
        self.id = {t: i for i, t in enumerate(self.text)}
        self.start = meta["tokenizer.ggml.bos_token_id"]

    def encode(self, s):
        ids = [self.start]
        for piece in re.findall(r"'t|'s| ?[A-Za-z]+| ?[^\sA-Za-z]|\n", s):
            while piece:
                n = next(n for n in range(len(piece), 0, -1) if piece[:n] in self.id)
                ids.append(self.id[piece[:n]])
                piece = piece[n:]
        return ids


class Llama:
    def __init__(self):
        gguf = GGUF(find_file())
        self.tokens = Tokens(gguf.meta)
        self.w = {n: gguf.load(n) for n in gguf.tensors if n != "rope_freqs.weight"}
        self.layers = gguf.meta["llama.block_count"]
        self.heads = gguf.meta["llama.attention.head_count"]
        self.kv_heads = gguf.meta["llama.attention.head_count_kv"]
        self.eps = gguf.meta["llama.attention.layer_norm_rms_epsilon"]
        self.head_size = 64
        steps = torch.arange(0, self.head_size, 2).float() / self.head_size
        self.angles = 1 / gguf.meta["llama.rope.freq_base"] ** steps
        if "rope_freqs.weight" in gguf.tensors:
            self.angles = self.angles / gguf.load("rope_freqs.weight")

    def norm(self, x, weight):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * weight

    def run(self, ids):
        """Return attention [layer, head, from, to], vectors [layer, token, size] and logits."""
        n, table = len(ids), self.w["token_embd.weight"]
        x = table[ids]
        turn = torch.outer(torch.arange(n).float(), self.angles)
        cos, sin = turn.cos(), turn.sin()

        def rotate(q):  # rotary position embedding
            a, b = q[..., 0::2], q[..., 1::2]
            return torch.stack([a * cos - b * sin, a * sin + b * cos], -1).flatten(-2)

        no_peeking = torch.full((n, n), -math.inf).triu(1)
        attention, vectors = [], [x]
        for layer in range(self.layers):
            w = lambda name: self.w[f"blk.{layer}.{name}.weight"]
            split = lambda y, name, heads: (y @ w(name).T).view(n, heads, self.head_size).transpose(0, 1)
            # Talk: attention
            y = self.norm(x, w("attn_norm"))
            share = self.heads // self.kv_heads
            q = rotate(split(y, "attn_q", self.heads))
            k = rotate(split(y, "attn_k", self.kv_heads)).repeat_interleave(share, 0)
            v = split(y, "attn_v", self.kv_heads).repeat_interleave(share, 0)
            weights = (q @ k.transpose(1, 2) / math.sqrt(self.head_size) + no_peeking).softmax(-1)
            attention.append(weights)
            x = x + (weights @ v).transpose(0, 1).reshape(n, -1) @ w("attn_output").T
            # Think alone: feed-forward
            y = self.norm(x, w("ffn_norm"))
            gate = torch.nn.functional.silu(y @ w("ffn_gate").T)
            x = x + (gate * (y @ w("ffn_up").T)) @ w("ffn_down").T
            vectors.append(x)
        logits = self.norm(x, self.w["output_norm.weight"]) @ self.w.get("output.weight", table).T
        return torch.stack(attention), torch.stack(vectors), logits

    def next_tokens(self, s, top=5):
        chances = self.run(self.tokens.encode(s))[2][-1].softmax(-1)
        return [(self.tokens.text[i], round(100 * float(chances[i]), 2)) for i in chances.topk(top).indices]
