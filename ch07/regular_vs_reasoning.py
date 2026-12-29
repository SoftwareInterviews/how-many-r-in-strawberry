"""Chapter 7: a regular chat model and a reasoning model, asked the same plain questions.

Neither is told how to work. Uses the same twelve words as counting.py, each asked several times.
"""
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
sys.stdout.reconfigure(encoding="utf-8")

from lmstudio import chat
from words import QUESTIONS

MODEL = sys.argv[1] if len(sys.argv) > 1 else "deepseek-r1-distill-llama-8b"
TRIES = int(sys.argv[2]) if len(sys.argv) > 2 else 5
NUMBERS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten".split())}
NUMBERS |= {"once": 1, "twice": 2, "no": 0}
SECOND_THOUGHTS = r"\b(wait|hold on|let me (?:double[- ]?check|check|verify|recheck|try)|double[- ]?check(?:ing)?|to verify|to ensure accuracy)\b"


def final_number(answer):
    """The boxed number if there is one, or else the last number given as a count."""
    boxed = re.findall(r"\\boxed\{\D*(\d+)", answer)
    if boxed:
        return int(boxed[-1])
    word = "|".join(NUMBERS)
    found = re.findall(rf"\b(\d+|{word})\b(?:\W+(?:times?|occurrences?|instances?|\w['’]?s?\b))", answer.lower().replace("*", ""))
    found = found or re.findall(rf"\b(\d+|{word})\b", answer.lower())
    return (int(found[-1]) if found[-1].isdigit() else NUMBERS[found[-1]]) if found else None


right, before, doubts, kept = 0, [], 0, []
print(f"{MODEL}, temperature 0.6, {TRIES} tries each", flush=True)
for word, letter in QUESTIONS:
    truth, said = word.count(letter), []
    for _ in range(TRIES):
        reply = chat(MODEL, f'How many times does the letter "{letter}" appear in "{word}"?', max_tokens=3000, temperature=0.6)
        thinking, answer = (reply.get("reasoning_content") or "").strip(), reply["content"].strip()
        if "</think>" in answer:
            thinking, answer = (part.replace("<think>", "").strip() for part in answer.split("</think>", 1))
        n = final_number(answer)
        said.append(n)
        right += n == truth
        before.append(len(thinking.split()))
        doubts += bool(re.search(SECOND_THOUGHTS, f"{thinking} {answer}", re.I))
        kept.append((word, letter, truth, n, thinking, answer))
    print(f"  {word:14}{letter:3} truth {truth}   said {said}", flush=True)
total = len(kept)
print(f"\n  right {right}/{total}\n  replies that thought before answering {sum(b > 0 for b in before)}/{total}, "
      f"median {statistics.median(before):.0f} words, longest {max(before)}\n  replies with a second thought {doubts}/{total}")
for word, letter, truth, n, thinking, answer in kept:
    print(f"\n=== {letter} in {word}: truth {truth}, said {n}\n--- thinking\n{thinking}\n--- answer\n{answer}")
