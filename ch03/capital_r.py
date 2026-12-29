"""Chapter 3: does it matter whether the question says R or r? (No tool, no working.)"""
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
sys.stdout.reconfigure(encoding="utf-8")

from lmstudio import chat, next_tokens, show

MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5-14b-instruct"
QUESTIONS = ['How many R\'s are in the word "strawberry"?', 'How many r\'s are in the word "strawberry"?',
             'How many R\'s are in the word "STRAWBERRY"?', 'How many P\'s are in the word "apple"?',
             'How many p\'s are in the word "apple"?']
print(MODEL)
with ThreadPoolExecutor(4) as pool:
    for q in QUESTIONS:
        print(f"\n=== {q}")
        show("  after 'There are':", next_tokens(MODEL, q, "There are"), 4)
        show("  after 'The word ... contains':", next_tokens(MODEL, q, f"The word {q.split('word ')[1][:-1]} contains"), 4)
        replies = pool.map(lambda _: chat(MODEL, q, 24, temperature=1.0)["content"].strip().split("\n")[0], range(15))
        for reply, n in Counter(replies).most_common():
            print(f"  {n:2} of 15: {reply}")
