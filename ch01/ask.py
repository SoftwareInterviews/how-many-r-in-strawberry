"""Chapter 1: ask the strawberry question many times, then ask "Are you sure?" """
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
sys.stdout.reconfigure(encoding="utf-8")

import re
from collections import Counter

from lmstudio import chat, start_fresh

MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5-14b-instruct"
QUESTION = 'How many r\'s are in the word "strawberry"?'
WORDS = {"no": 0, "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4}


def number_in(answer):
    """The first number in the answer, written as a digit or a word."""
    found = re.search(r"\b(\d+|no|zero|one|two|three|four)\b", answer.lower())
    return None if not found else WORDS.get(found[1], int(found[1]) if found[1].isdigit() else None)


def ask():
    start_fresh(MODEL)
    return chat(MODEL, QUESTION, max_tokens=40)["content"].strip()


answers = [ask() for _ in range(15)]
print(f"{MODEL}, asked {len(answers)} times. The right answer is 3.")
for number, times in Counter(map(number_in, answers)).most_common():
    print(f"  said {number}: {times} times")

print("\nThen: are you sure?")
for _ in range(20):
    first = ask()
    second = chat(MODEL, [{"role": "user", "content": QUESTION}, {"role": "assistant", "content": first},
                          {"role": "user", "content": "Are you sure? Count again."}], max_tokens=70)["content"].strip()
    print(f"  You: {QUESTION}\n  AI:  {first}\n  You: Are you sure? Count again.\n  AI:  {second}\n")
