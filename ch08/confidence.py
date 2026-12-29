"""Chapter 8: is the model right as often as it is sure? Multiplication, with no working allowed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
sys.stdout.reconfigure(encoding="utf-8")

import random
import re

from lmstudio import answer_with_confidence, chat

MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5-14b-instruct"
random.seed(1)
EACH = 15

print(f"{MODEL}\n  digits   right   average confidence")
results = []
for digits in (1, 2, 3, 4):
    group = []
    for _ in range(EACH):
        a, b = (random.randint(max(2, 10 ** (digits - 1)), 10 ** digits - 1) for _ in range(2))
        said, sure = answer_with_confidence(MODEL, f"What is {a} x {b}? Reply with only the number.")
        group.append((a, b, re.sub(r"\D", "", said), sure))
    results += group
    right = sum(said == str(a * b) for a, b, said, _ in group)
    print(f"  {digits} x {digits}  {right:3}/{EACH}   {100 * sum(g[3] for g in group) / EACH:.0f}%")

print("\nWrong, but sure:")
wrong = sorted((r for r in results if r[2] != str(r[0] * r[1])), key=lambda r: -r[3])
for a, b, said, sure in wrong[:5]:
    print(f"  {a} x {b} = {a * b:,}. It said {int(said or 0):,}, {100 * sure:.0f}% sure")

print("\nAsked about a book that doesn't exist:")
question = 'In two sentences, what is the plot of the 1987 novel "The Clockmaker\'s Third Umbrella" by Helena Voss-Tarrant?'
print(f"  You: {question}\n  AI:  {chat(MODEL, question, max_tokens=110, temperature=0)['content'].strip()}")
