"""Chapter 8: when the model is 90% sure, is it right nine times in ten?"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
sys.stdout.reconfigure(encoding="utf-8")

import random
import re

from lmstudio import answer_with_confidence

MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5-14b-instruct"
random.seed(8)
SIZES = [(2, 2), (1, 4), (2, 3), (3, 3)]  # digits in each number, from easy to hard
EACH = 40

results = []
print(f"{MODEL}\n  digits   right   average confidence")
for size in SIZES:
    group = []
    for _ in range(EACH):
        a, b = (random.randint(max(2, 10 ** (d - 1)), 10 ** d - 1) for d in size)
        said, sure = answer_with_confidence(MODEL, f"What is {a} x {b}? Reply with only the number.")
        group.append((sure, re.sub(r"\D", "", said) == str(a * b)))
    results += group
    print(f"  {size[0]} x {size[1]}  {sum(ok for _, ok in group):4}/{EACH}   {100 * sum(s for s, _ in group) / EACH:.0f}%", flush=True)

print("\n  how sure it was   questions   average confidence   actually right")
for low, high in ((0, .25), (.25, .5), (.5, .95), (.95, 1.01)):
    group = [r for r in results if low <= r[0] < high]
    if group:
        n = len(group)
        print(f"  {100 * low:3.0f}-{min(100, 100 * high):3.0f}%          {n:4}          {100 * sum(s for s, _ in group) / n:4.0f}%"
              f"              {100 * sum(ok for _, ok in group) / n:4.0f}%  ({sum(ok for _, ok in group)}/{n})")
