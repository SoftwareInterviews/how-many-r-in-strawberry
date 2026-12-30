"""Chapter 3: what one model expects to come next. Needs LM Studio (see the README)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
sys.stdout.reconfigure(encoding="utf-8")

from lmstudio import next_tokens, show, start_fresh

MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5-14b-instruct"


def fresh_tokens(question, answer_so_far=None):
    start_fresh(MODEL)
    return next_tokens(MODEL, question, answer_so_far)


STRAWBERRY = 'How many r\'s are in the word "strawberry"?'

show("Fridge", fresh_tokens("Tell me a story.", "I opened the fridge, and to my surprise, there was a"), 12)
show("Once upon a", fresh_tokens("Tell me a story.", "Once upon a"), 3)
show("Paris", fresh_tokens("What is the capital of France?", "The capital of France is"), 3)
show("Strawberry: how the answer starts", fresh_tokens(STRAWBERRY), 3)
show('Strawberry: "There are ..."', fresh_tokens(STRAWBERRY, "There are"), 4)
show("  ... and after the space", fresh_tokens(STRAWBERRY, "There are "), 4)
show('Strawberry: "There is ..."', fresh_tokens(STRAWBERRY, "There is"), 4)
show('Strawberry: "The word ... contains ..."', fresh_tokens(STRAWBERRY, 'The word "strawberry" contains'), 12)
show("  ... and after the space", fresh_tokens(STRAWBERRY, 'The word "strawberry" contains '), 4)
