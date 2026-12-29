"""Chapter 9: cut this book into chunks, search them by meaning, and compare with searching for words."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
sys.stdout.reconfigure(encoding="utf-8")

import os
import re

import numpy as np

from lmstudio import post

EMBEDDER = "text-embedding-nomic-embed-text-v1.5"
BOOK = Path(os.environ.get("BOOK_CHAPTERS", "chapters"))  # folders 01-... to 08-..., each with a chapter.md
CHUNK_WORDS = 120
QUESTIONS = [  # worded to share few words with the passage that answers them
    ("Why does the chatbot give a different reply every time I ask?", 3),
    ("Does it cost more to use AI in Tamil than in English?", 2),
    ("How can a file be shrunk so it runs on my own laptop?", 6),
    ("Who got in trouble for trusting made-up legal precedents?", 8),
    ("How does it know if a bank is for money or beside a river?", 5),
    ("Is it worth waiting while the AI ponders for a minute?", 7),
]


def chunks():
    """Yield (chapter number, text) for paragraphs packed into chunks of about CHUNK_WORDS words."""
    if not BOOK.is_dir():
        raise SystemExit("This one searches the book's own chapters, which aren't in this repo. "
                         "Set BOOK_CHAPTERS to a folder with 01-name/chapter.md to 08-name/chapter.md.")
    for number in range(1, 9):
        chapter = next(BOOK.glob(f"{number:02}-*/chapter.md")).read_text(encoding="utf-8").split("::: key-terms")[0]
        held = []
        for paragraph in re.split(r"\n\s*\n", chapter):
            if paragraph.startswith((":::", "![", "#")):
                continue
            held.append(paragraph.strip())
            if sum(len(p.split()) for p in held) >= CHUNK_WORDS:
                yield number, " ".join(held)
                held = []
        if held:
            yield number, " ".join(held)


def embed(texts, kind):
    """One unit-length vector per text. This model wants to know if it's reading a document or a query."""
    out = []
    for i in range(0, len(texts), 32):
        reply = post("embeddings", {"model": EMBEDDER, "input": [f"search_{kind}: {t}" for t in texts[i:i + 32]]})
        out += [d["embedding"] for d in reply["data"]]
    v = np.array(out)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def words(text):
    return set(re.findall(r"[a-z]{4,}", text.lower()))


if __name__ == "__main__":
    library = list(chunks())
    vectors = embed([t for _, t in library], "document")
    print(f"{len(library)} chunks, {vectors.shape[1]} numbers each\n")
    hits = {"by meaning": 0, "by shared words": 0}
    for (question, chapter), q in zip(QUESTIONS, embed([q for q, _ in QUESTIONS], "query")):
        by_meaning = np.argsort(-(vectors @ q))[:3]
        by_words = sorted(range(len(library)), key=lambda i: -len(words(question) & words(library[i][1])))[:3]
        print(f"{question}  (answered in Chapter {chapter})")
        for way, found in (("by meaning", by_meaning), ("by shared words", by_words)):
            hits[way] += library[found[0]][0] == chapter
            print(f"  {way:16} chapters {[library[i][0] for i in found]}  first: {library[found[0]][1][:95]!r}")
        print(f"  similarity of the top three: {[round(float(vectors[i] @ q), 2) for i in by_meaning]}\n")
    print("Right chapter in first place: " + ", ".join(f"{w} {n}/{len(QUESTIONS)}" for w, n in hits.items()))
