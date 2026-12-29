"""Chapter 7: three-digit multiplication, blurted out and then worked out on paper.

Uses the same 15 questions as the 3 x 3 row in Chapter 8's confidence.py.
"""
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
sys.stdout.reconfigure(encoding="utf-8")

from lmstudio import chat

MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5-14b-instruct"
random.seed(1)
pairs = [[tuple(random.randint(max(2, 10 ** (d - 1)), 10 ** d - 1) for _ in range(2)) for _ in range(15)]
         for d in (1, 2, 3)][-1]
last_number = lambda s: (re.findall(r"\d[\d,]*", s) or ["0"])[-1].replace(",", "")

right = [0, 0]
print(f"{MODEL}\n  {'question':14}{'truth':>9}{'blurted':>10}{'worked out':>12}")
for a, b in pairs:
    blurted = last_number(chat(MODEL, f"What is {a} x {b}? Reply with only the number.", 12, 0)["content"])
    working = chat(MODEL, f"What is {a} x {b}? Split {b} into hundreds, tens and units. Multiply {a} by each part, "
                          f"then add the results one at a time. Be brief, and use plain text. End with the final number.", 220, 0)["content"].strip()
    worked = last_number(working)
    right[0] += blurted == str(a * b)
    right[1] += worked == str(a * b)
    print(f"  {f'{a} x {b}':14}{a * b:>9}{blurted:>10}{worked:>12}", flush=True)
print(f"\n  right: blurted {right[0]}/15, worked out {right[1]}/15\n\nThe last one, worked out:\n{working}")
