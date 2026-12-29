"""Chapter 9: answer questions about this book from memory, then after looking them up (RAG)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np

from lmstudio import chat
from retrieval import chunks, embed

MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5-14b-instruct"
QUESTIONS = ["In the book 'How Many R's in Strawberry?', how many parameters does the author's tiny model have?",
             "In the book 'How Many R's in Strawberry?', how many invented novels did the author ask about?",
             "In the book 'How Many R's in Strawberry?', what is the author's favourite film?"]
library = list(chunks())
vectors = embed([t for _, t in library], "document")
print(MODEL)
for question, q in zip(QUESTIONS, embed(QUESTIONS, "query")):
    found = np.argsort(-(vectors @ q))[:3]
    notes = "\n\n".join(library[i][1] for i in found)
    prompt = f"Extracts:\n{notes}\n\nUsing only these extracts, answer in one sentence. If they don't say, say so. {question}"
    print(f"\n  {question}\n    from memory:    {chat(MODEL, question + ' Answer in one sentence.', 70, 0)['content'].strip()}"
          f"\n    looked up (from chapters {[library[i][0] for i in found]}): {chat(MODEL, prompt, 70, 0)['content'].strip()}")
