"""Chapter 2: check every token split, number and count the chapter quotes.

Uses OpenAI's published tokenizers, which tiktoken downloads the first time it runs.
"""
import re
import sys
from pathlib import Path

import tiktoken

sys.stdout.reconfigure(encoding="utf-8")
GPT2, GPT4, GPT4O = (tiktoken.get_encoding(n) for n in ("gpt2", "cl100k_base", "o200k_base"))
NAMES = {GPT2: "GPT-2", GPT4: "GPT-4", GPT4O: "GPT-4o"}


def pieces(encoding, text):
    """The text of each token. Tokens that are only part of a character show as raw bytes."""
    out = []
    for i in encoding.encode(text):
        raw = encoding.decode_single_token_bytes(i)
        try:
            out.append(raw.decode("utf-8"))
        except UnicodeDecodeError:
            out.append("<" + raw.hex(" ") + ">")
    return out


failures = 0


def check(what, found, expected):
    global failures
    ok = found == expected
    failures += not ok
    print(f"  {'ok ' if ok else 'NO '} {what}: {found}" + ("" if ok else f"   the book says {expected}"))


print("Splits")
for encoding, text, expected in [
    (GPT4, "strawberry", "str|aw|berry"), (GPT4O, "strawberry", "st|raw|berry"),
    (GPT4, "How many r's are in strawberry?", "How| many| r|'s| are| in| strawberry|?"),
    (GPT4, "Strawberry", "Str|aw|berry"), (GPT4, "STRAWBERRY", "ST|RAW|B|ERRY"),
    (GPT4, '"strawberry"', '"|str|aw|berry|"'), (GPT4, " raspberries", " rasp|berries"),
    (GPT4, " strawberry", " strawberry"), (GPT4, " strawbery", " straw|bery"),
    (GPT4, "strawberries", "str|aw|berries"), (GPT4, " unhappiness", " unh|appiness"),
    (GPT4, "9.11", "9|.|11"), (GPT4, "9.9", "9|.|9"), (GPT4, "1234567", "123|456|7"),
    (GPT4O, "人工智能", "人工|智能"),
    (GPT4O, "படித்துக்கொண்டிருந்தேன்", "ப|ட|ித்த|ுக்க|ொண்ட|ிருந்த|ேன்"),
]:
    check(f"{NAMES[encoding]} {text!r}", "|".join(pieces(encoding, text)), expected)

print("\nToken numbers in GPT-4")
for text, expected in [("str", 496), ("aw", 675), ("berry", 15717), (" strawberry", 73700),
                       ("app", 680), (" unh", 31175), ("appiness", 67391), (" unhappy", 43251)]:
    check(repr(text), GPT4.encode(text), [expected])

print("\nHow GPT-4's tokenizer glues ' unhappiness' together (tile number, then the pieces)")
ranks = {GPT4.decode_single_token_bytes(i): i for i in range(100256)}
parts = [bytes([b]) for b in " unhappiness".encode()]
while True:
    pairs = [(ranks[a + b], i) for i, (a, b) in enumerate(zip(parts, parts[1:])) if a + b in ranks]
    if not pairs:
        break
    number, i = min(pairs)
    parts[i:i + 2] = [parts[i] + parts[i + 1]]
    print(f"      {number:>6}  " + "|".join(p.decode() for p in parts))
check("' unha' is a tile", b" unha" in ranks, False)

print("\nBerries with a space in front: tokens in GPT-2, GPT-4 and GPT-4o")
for word in (" raspberry", " blueberry", " strawberry"):
    print(f"      {word!r}:", ["|".join(pieces(e, word)) for e in NAMES])

print("\nTokens per word")
for text, expected in [("草莓", [None, 5, 2]), ("படித்துக்கொண்டிருந்தேன்", [69, 31, 7])]:
    counts = [len(e.encode(text)) for e in NAMES]
    check(text, [c if x is not None else None for c, x in zip(counts, expected)], expected)

print("\nThe token tax: GPT-4 and GPT-4o")
for text, expected in [("I love eating strawberries.", [5, 5]), ("我爱吃草莓。", [11, 6]),
                       ("எனக்கு ஸ்ட்ராபெர்ரி சாப்பிடப் பிடிக்கும்.", [52, 17])]:
    check(text, [len(e.encode(text)) for e in (GPT4, GPT4O)], expected)

print("\nVocabulary sizes")
for encoding in NAMES:
    print(f"      {NAMES[encoding]}: {encoding.n_vocab:,}")

print("\nEverything matches the book." if not failures else f"\n{failures} differences from the book.")
