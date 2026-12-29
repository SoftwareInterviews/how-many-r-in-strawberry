"""Chapter 5: what does "it" mean? Asked of the larger model. Needs LM Studio (see the README)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
sys.stdout.reconfigure(encoding="utf-8")

from lmstudio import next_tokens, show

MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5-14b-instruct"

for word in ("big", "small"):
    question = f"The trophy didn't fit in the suitcase because it was too {word}. What was too {word}?"
    show(f"Too {word}", next_tokens(MODEL, question, f"The thing that was too {word} was the"), 3)
