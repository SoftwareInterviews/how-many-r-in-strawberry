"""Chapter 6: train a tiny character-level language model on Chapters 1 to 5 of this book.

    python tiny_model.py                  watch it learn, then memorise
    python tiny_model.py learning-rates   compare three learning rates

training_text.txt is a snapshot of the chapters, so later edits to the book don't change the
results. The published numbers came from an NVIDIA GPU; other hardware will differ slightly.
"""
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8")

# Hyperparameters: chosen by a person, before training
CONTEXT, SIZE, HEADS, LAYERS = 128, 192, 6, 4
BATCH, LEARNING_RATE, STEPS = 64, 1e-3, 1717

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(1)

text = (Path(__file__).parent / "training_text.txt").read_bytes().decode("utf-8")
letters = sorted(set(text))
number = {c: i for i, c in enumerate(letters)}
paragraphs = text.split("\n")
unseen_text = "\n".join(paragraphs[9::10])  # one paragraph in ten is held back
train_text = "\n".join(p for i, p in enumerate(paragraphs) if i % 10 != 9)
encode = lambda s: torch.tensor([number[c] for c in s], device=device)
train, unseen = encode(train_text), encode(unseen_text)


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm_1, self.norm_2 = nn.LayerNorm(SIZE), nn.LayerNorm(SIZE)
        self.query_key_value = nn.Linear(SIZE, 3 * SIZE)
        self.output = nn.Linear(SIZE, SIZE)
        self.think = nn.Sequential(nn.Linear(SIZE, 4 * SIZE), nn.GELU(), nn.Linear(4 * SIZE, SIZE))

    def forward(self, x):
        b, n, _ = x.shape
        q, k, v = (z.view(b, n, HEADS, -1).transpose(1, 2) for z in self.query_key_value(self.norm_1(x)).chunk(3, -1))
        talk = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.output(talk.transpose(1, 2).reshape(b, n, SIZE))
        return x + self.think(self.norm_2(x))


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.letters = nn.Embedding(len(letters), SIZE)
        self.positions = nn.Embedding(CONTEXT, SIZE)
        self.layers = nn.Sequential(*[Layer() for _ in range(LAYERS)])
        self.norm = nn.LayerNorm(SIZE)
        self.scores = nn.Linear(SIZE, len(letters))

    def forward(self, ids):
        x = self.letters(ids) + self.positions(torch.arange(ids.shape[1], device=device))
        return self.scores(self.norm(self.layers(x)))


model = TinyModel().to(device)
for parameter in model.parameters():
    if parameter.dim() > 1:
        nn.init.normal_(parameter, 0, 0.02)


def loss_on(data, batch=BATCH):
    starts = torch.randint(len(data) - CONTEXT - 1, (batch,))
    x = torch.stack([data[s:s + CONTEXT] for s in starts])
    y = torch.stack([data[s + 1:s + CONTEXT + 1] for s in starts])
    return F.cross_entropy(model(x).view(-1, len(letters)), y.view(-1))


@torch.no_grad()
def measure():
    return [sum(loss_on(d, 128).item() for _ in range(6)) / 6 for d in (train, unseen)]


@torch.no_grad()
def write(length=150, start="The model ", temperature=0.8):
    torch.manual_seed(7)
    ids = encode(start)[None]
    for _ in range(length):
        chances = (model(ids[:, -CONTEXT:])[0, -1] / temperature).softmax(-1)
        ids = torch.cat([ids, torch.multinomial(chances, 1)[None]], 1)
    return "".join(letters[i] for i in ids[0].tolist())


def step(optimizer):
    loss = loss_on(train)          # forward pass and loss
    optimizer.zero_grad()
    loss.backward()                # backward pass
    nn.utils.clip_grad_norm_(model.parameters(), 1)
    optimizer.step()               # update


def watch_it_learn():
    total = sum(p.numel() for p in model.parameters())
    biases = sum(p.numel() for name, p in model.named_parameters() if name.endswith("bias"))
    print(f"{total:,} parameters, {biases:,} of them biases. Trained on {len(train_text):,} characters.")
    print(f"Guessing blindly among {len(letters)} characters gives a loss of {math.log(len(letters)):.2f}\n")
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    measured = {0, 10, 25, 50, 100, 200, 300, 400, 500, 600, 700, 800, 1000, 1250, 1500}
    print("  step  training  unseen")
    for s in range(STEPS):
        if s in measured:
            a, b = measure()
            print(f"  {s:4}  {a:8.3f}  {b:6.3f}")
        if s in (0, 100, 400):
            print(f"        writes: {write()!r}")
        step(optimizer)
    sample = write(600)[10:]
    copied = sum(sample[i:i + 30] in train_text for i in range(len(sample) - 30)) / (len(sample) - 30)
    print(f"\nAfter {STEPS} steps it writes: {sample[:330]!r}")
    print(f"{100 * copied:.0f}% of its 30-character stretches are copied straight from the training text")


def compare_learning_rates():
    beginning = {k: v.clone() for k, v in model.state_dict().items()}
    for rate in (1e-5, 1e-3, 1e-1):
        model.load_state_dict(beginning)
        optimizer = torch.optim.AdamW(model.parameters(), lr=rate)
        losses = []
        for s in range(301):
            if s % 50 == 0:
                losses.append(round(measure()[1], 2))
            step(optimizer)
        print(f"{rate:g}: loss on unseen text {losses}\n  writes: {write(60)!r}")


if __name__ == "__main__":
    compare_learning_rates() if "learning-rates" in sys.argv else watch_it_learn()
