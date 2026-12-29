"""Chapter 6: round the weights of Llama 3.2 1B harder and harder, and see when it breaks."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
sys.stdout.reconfigure(encoding="utf-8")

import math

import torch
from llama import Llama

model = Llama()
print(f"{sum(w.numel() for w in model.w.values()):,} parameters; bias tensors: {sum(n.endswith('bias') for n in model.w)}")

passage = (Path(__file__).parent / "passage.txt").read_text(encoding="utf-8")
ids = model.tokens.encode(passage)
original = {n: w.clone() for n, w in model.w.items() if w.dim() == 2 and n != "token_embd.weight"}


def report(bits):
    logits = model.run(ids)[2]
    loss = float(torch.nn.functional.cross_entropy(logits[:-1], torch.tensor(ids[1:])))
    chances = model.run(model.tokens.encode("The capital of France is"))[2][-1].softmax(-1)
    print(f"  {bits} bits: Paris {100 * float(chances[model.tokens.id[' Paris']]):5.1f}%   loss {loss:.1f}")


print(f"Guessing blindly gives a loss of {math.log(len(model.tokens.text)):.1f}")
report(8)  # the file is already 8-bit
for bits in (6, 4, 3, 2):
    top = 2 ** (bits - 1) - 1
    for name, w in original.items():
        blocks = w.reshape(-1, 32)
        scale = blocks.abs().amax(1, keepdim=True) / top + 1e-12
        model.w[name] = ((blocks / scale).round().clamp(-top, top) * scale).reshape(w.shape)
    report(bits)
