"""Chapter 5: does it help to put the question before a long document, not only after it?

Each document is a day's log from an invented hire shop. The question asks for everyone who fits
two conditions, so the reader has to notice several lines scattered through the page.
"""
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
sys.stdout.reconfigure(encoding="utf-8")

from lmstudio import chat

MODEL = "qwen2.5-14b-instruct"
DOCUMENTS = int(sys.argv[1]) if len(sys.argv) > 1 else 40
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 2026
LINES = 40

NAMES = ("Ada Ben Chloe Dev Elif Femi Grace Hana Ivan Jaya Karim Lena Mateo Nisha Omar Priya Quinn Rosa Sam Tara "
         "Uma Victor Wen Xavier Yusuf Zoe Amara Bruno Carmen Diego Esther Farah Gita Hugo Ines Jonas Keiko Luca Mina Noor").split()
ITEMS = ["a tent", "a ladder", "a carpet cleaner", "a drill", "a kayak", "a projector", "a sewing machine", "a bicycle"]
PAID = ["by card", "in cash", "by bank transfer"]
BACK = ["on time", "a day late", "two days late"]
EXTRA = ["", " It needed a clean.", " They asked about weekend prices.", " The box was missing its label.", " They'd been in before."]


def make(rng):
    rows = [(name, rng.choice(ITEMS), rng.choice(PAID), rng.choice(BACK)) for name in rng.sample(NAMES, LINES)]
    page = " ".join(f"{n} hired {i}, paid {p} and brought it back {b}.{rng.choice(EXTRA)}" for n, i, p, b in rows)
    paid = rng.choice(PAID)
    truth = {n for n, _, p, b in rows if p == paid and b != "on time"}
    question = (f"Who paid {paid} and brought their item back late (by one day or two)? "
                "Reply with only the names, separated by commas.")
    return page, question, truth


ORDERS = {
    "question last": "{page}\n\n{question}",
    "question first": "{question}\n\n{page}",
    "first and last": "{question}\n\n{page}\n\n{question}",
}
rng = random.Random(SEED)
exact, missed, extra, total = dict.fromkeys(ORDERS, 0), dict.fromkeys(ORDERS, 0), dict.fromkeys(ORDERS, 0), 0
print(f"{MODEL}, {DOCUMENTS} documents of {LINES} people, seed {SEED}, temperature 0", flush=True)
for number in range(DOCUMENTS):
    page, question, truth = make(rng)
    total += len(truth)
    row = f"  {number + 1:3}  to find {len(truth):2}"
    for order, shape in ORDERS.items():
        reply = chat(MODEL, shape.format(page=page, question=question), 120, temperature=0)["content"]
        said = set(re.findall(r"[A-Z][a-z]+", reply)) & set(NAMES)
        exact[order] += said == truth
        missed[order] += len(truth - said)
        extra[order] += len(said - truth)
        row += f"   {order}: missed {len(truth - said)}, wrong {len(said - truth)}"
    print(row, flush=True)
print(f"\n  {total} names to find in all")
for order in ORDERS:
    print(f"  {order:15} perfect lists {exact[order]}/{DOCUMENTS}   missed {missed[order]}   wrongly added {extra[order]}")
