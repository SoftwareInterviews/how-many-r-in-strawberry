"""Chapter 3: what one model expects to come next. Needs LM Studio (see the README)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
sys.stdout.reconfigure(encoding="utf-8")

from lmstudio import next_tokens, show

MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5-14b-instruct"
STRAWBERRY = 'How many r\'s are in the word "strawberry"?'

show("Fridge", next_tokens(MODEL, "Tell me a story.", "I opened the fridge, and to my surprise, there was a"), 12)
show("Once upon a", next_tokens(MODEL, "Tell me a story.", "Once upon a"), 3)
show("Paris", next_tokens(MODEL, "What is the capital of France?", "The capital of France is"), 3)
show("Strawberry: how the answer starts", next_tokens(MODEL, STRAWBERRY), 3)
show('Strawberry: "There are ..."', next_tokens(MODEL, STRAWBERRY, "There are"), 4)
show("  ... and after the space", next_tokens(MODEL, STRAWBERRY, "There are "), 4)
show('Strawberry: "There is ..."', next_tokens(MODEL, STRAWBERRY, "There is"), 4)
show('Strawberry: "The word ... contains ..."', next_tokens(MODEL, STRAWBERRY, 'The word "strawberry" contains'), 12)
show("  ... and after the space", next_tokens(MODEL, STRAWBERRY, 'The word "strawberry" contains '), 4)
