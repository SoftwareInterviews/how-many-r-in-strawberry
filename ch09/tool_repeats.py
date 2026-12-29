"""Chapter 9: the tool says 3. How often does the model pass that on, and does the wording matter?"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
sys.stdout.reconfigure(encoding="utf-8")

import re

from tool_use import MODEL, agent

TRIES = 20
WORDINGS = {
    "capital R, as in the book": 'How many R\'s are in the word "strawberry"?',
    "capital R, trust the tool": 'How many R\'s are in the word "strawberry"? Use the tool, and report exactly the number it returns.',
    "small r": 'How many r\'s are in the word "strawberry"?',
    "all capitals": 'How many R\'s are in the word "STRAWBERRY"?',
    "the other wording, small r": 'How many times does the letter "r" appear in "strawberry"? Finish with only the number.',
    "the other wording, capital R": 'How many times does the letter "R" appear in "strawberry"? Finish with only the number.',
}


def attempt(question):
    """Return (what happened, the reply)."""
    log = []
    try:
        reply = " ".join(agent(question, log, temperature=1.0).split())
    except (TypeError, ValueError):  # the request had missing or unreadable arguments
        return "garbled request", ""
    if not log:
        return ("garbled request" if "count_letter" in reply else "tool not used"), reply
    if "returns:   3" not in log[-1]:
        return "asked the tool the wrong thing", reply
    denied = re.search(r"\b(no|zero|0|not contain|not appear|1|one|2|two)\b", reply.lower())
    return ("overruled the tool" if denied else "passed on 3" if re.search(r"\b(3|three)\b", reply.lower()) else "unclear"), reply


print(f"{MODEL}, {TRIES} tries each at temperature 1")
with ThreadPoolExecutor(4) as pool:
    for name, question in WORDINGS.items():
        results = list(pool.map(attempt, [question] * TRIES))
        kinds = [k for k, _ in results]
        print(f"\n{name}: " + ", ".join(f"{k} {kinds.count(k)}" for k in sorted(set(kinds))))
        for kind in sorted(set(kinds)):
            for reply in [r for k, r in results if k == kind][:3]:
                print(f"    {kind}: {reply[:150]}")
