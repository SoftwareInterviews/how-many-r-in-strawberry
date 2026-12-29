"""Chapter 3: "There are ..." or "There is ..."? One small word changes the number of r's."""
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
sys.stdout.reconfigure(encoding="utf-8")

from lmstudio import chat, next_tokens, show

MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5-14b-instruct"
TRIES = 100
QUESTION = 'How many r\'s are in the word "strawberry"?'

with ThreadPoolExecutor(4) as pool:
    replies = list(pool.map(lambda _: chat(MODEL, QUESTION, 24)["content"], range(TRIES)))
numbers = [re.search(r"\b(no|one|two|three|four|\d+)\b", reply.lower()) for reply in replies]
print(f"{MODEL}, asked {TRIES} times at temperature 1: {QUESTION}\n")
for number, n in Counter(m[1] if m else "?" for m in numbers).most_common():
    print(f"  said {number}: {n} times")
for start, n in Counter(" ".join(reply.split()[:2]) for reply in replies).most_common():
    print(f"  began {start!r}: {n} times")
print()
for so_far in (None, "There", "There are", "There are ", "There is", "There is "):
    show(f"Chances {'at the start' if so_far is None else f'after {so_far!r}'}", next_tokens(MODEL, QUESTION, so_far), 5)
