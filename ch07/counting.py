"""Chapter 7: does working it out on paper help a model count letters?"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
sys.stdout.reconfigure(encoding="utf-8")

import re

from lmstudio import chat
from words import QUESTIONS

MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5-14b-instruct"
WAYS = {
    "straight answer": ('How many times does the letter "{l}" appear in "{w}"? Reply with only a number.', 5),
    "spelled out for it": ('How many times does the letter "{l}" appear in "{s}"? Reply with only a number.', 5),
    "works it out": ('How many times does the letter "{l}" appear in "{w}"? Write each letter on its own line. '
                     'After each "{l}", write the running count. Finish with "Answer: " and the number.', 160),
    "checks each letter": ('How many times does the letter "{l}" appear in "{w}"? First spell the word with a space between '
                           'the letters. Then go through them as a numbered list, writing yes or no for whether each one '
                           'is "{l}". Then count the yeses. Finish with "Answer: " and the number.', 260),
}

right, examples = dict.fromkeys(WAYS, 0), {}
print(f"{MODEL}\n  {'word':14}{'letter':8}{'truth':7}" + "".join(f"{w:20}" for w in WAYS))
for word, letter in QUESTIONS:
    truth, row = word.count(letter), ""
    for way, (prompt, limit) in WAYS.items():
        reply = chat(MODEL, prompt.format(w=word, l=letter, s=" ".join(word)), limit, temperature=0)["content"]
        if word == "strawberry":
            examples[way] = reply.strip()
        numbers = re.findall(r"\d+", reply)
        said = int(numbers[-1]) if numbers else None
        right[way] += said == truth
        row += f"{str(said) + ('' if said == truth else '  x'):20}"
    print(f"  {word:14}{letter:8}{truth:<7}{row}")
print("\n  right: " + ", ".join(f"{way} {n}/{len(QUESTIONS)}" for way, n in right.items()))
print(f"\nThe strawberry, letter by letter:\n{examples['checks each letter']}")
print(f"\nThe strawberry, worked out with a running count:\n{examples['works it out']}")
