"""Chapter 10: does more help? Train the tiny model of Chapter 6 on more text, then with more parameters.

Each run stops learning at a different moment, so the score is the best loss on unseen text.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ch06"))
import tiny_model as tiny

CHECK_EVERY, PATIENCE, LONGEST = 25, 4, 3000


def best_loss(size, layers, share):
    torch.manual_seed(1)
    tiny.SIZE, tiny.LAYERS = size, layers
    tiny.model = tiny.TinyModel().to(tiny.device)
    for p in tiny.model.parameters():
        if p.dim() > 1:
            torch.nn.init.normal_(p, 0, 0.02)
    everything, tiny.train = tiny.train, tiny.train[: int(share * len(tiny.train))]
    optimizer = torch.optim.AdamW(tiny.model.parameters(), lr=tiny.LEARNING_RATE)
    best, waited = 99.0, 0
    for s in range(1, LONGEST + 1):
        tiny.step(optimizer)
        if s % CHECK_EVERY == 0:
            with torch.no_grad():
                torch.manual_seed(s)  # the same unseen snippets for every model
                loss = sum(tiny.loss_on(tiny.unseen, 128).item() for _ in range(4)) / 4
            best, waited = (loss, 0) if loss < best else (best, waited + 1)
            if waited == PATIENCE:
                break
    tiny.train = everything
    return best, sum(p.numel() for p in tiny.model.parameters()), s


print("More text, same model (192 numbers per vector, 4 layers)")
for share in (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1):
    best, _, steps = best_loss(192, 4, share)
    print(f"  {int(share * len(tiny.train)):7,} characters: loss {best:.2f}   (stopped at step {steps})")
print("\nMore parameters, same text")
for size, layers in ((24, 2), (48, 2), (96, 3), (192, 4)):
    best, parameters, steps = best_loss(size, layers, 1)
    print(f"  {parameters:9,} parameters: loss {best:.2f}   (stopped at step {steps})")
