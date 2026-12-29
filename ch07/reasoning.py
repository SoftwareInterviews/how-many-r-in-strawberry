"""Chapter 7: watch a reasoning model think about the strawberry before it answers."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
sys.stdout.reconfigure(encoding="utf-8")

from lmstudio import chat

MODEL = sys.argv[1] if len(sys.argv) > 1 else "deepseek-r1-distill-llama-8b"
reply = chat(MODEL, 'How many times does the letter "r" appear in "strawberry"?', max_tokens=1500, temperature=0.6)
thinking, answer = reply.get("reasoning_content") or "", reply["content"].strip()
print(f"{MODEL}\n\nTHINKING ({len(thinking.split())} words)\n{thinking.strip()}\n\nANSWER ({len(answer.split())} words)\n{answer}")
