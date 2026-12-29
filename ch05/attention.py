"""Chapter 5: who looks at whom inside Llama 3.2 1B."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
sys.stdout.reconfigure(encoding="utf-8")

import torch
from llama import Llama

model = Llama()
text = model.tokens.text


def look(s):
    ids = model.tokens.encode(s)
    attention, vectors, logits = model.run(ids)
    return [text[i] for i in ids], attention, vectors, logits


print("Check that the model works")
for s in ("The capital of France is", "Once upon a"):
    print(f"  {s} ->", model.next_tokens(s, 3))

print("\nWhere 'bank' looks (average of all layers and heads, without the start marker)")
RIVER, MONEY = "The ducks climbed out of the river onto the bank", "She needed a loan, so she went to the bank"
for s in (RIVER, MONEY):
    words, attention, _, _ = look(s)
    share = attention[:, :, -1, 1:].mean((0, 1))
    print("  " + " ".join(f"{w.strip()}:{100 * float(p):.0f}%" for w, p in zip(words[1:], share / share.sum())))

print("\nHow alike the vectors for 'bank' are, layer by layer")
bank = {s: look(s)[2][:, -1] for s in (RIVER, "We went fishing and sat on the muddy bank", MONEY)}
river, river_2, money = bank.values()
for name, other in (("river and river", river_2), ("river and money", money)):
    print(f"  {name}:", [round(float(x), 2) for x in torch.cosine_similarity(river, other, -1)])

print("\nTrophy and suitcase")
for word in ("big", "small"):
    s = f"The trophy didn't fit in the suitcase because it was too {word}. What was too {word}? The"
    chances = look(s)[3][-1].softmax(-1)
    print(f"  too {word}:", {w: f"{100 * float(chances[model.tokens.id[' ' + w]]):.1f}%" for w in ("trophy", "suitcase")})

print("\nAn induction head: layer 11, head 24")
s = "The chef Oluwaseun Priya cooked dinner. Everyone thanked the chef Oluwaseun"
words, attention, _, _ = look(s)
head = attention[10, 23, -1]
print("  looks at", [(words[i], f"{100 * float(head[i]):.0f}%") for i in head.topk(3).indices])
print("  next token", model.next_tokens(s, 2))

print("\nAttention spent on the start marker, in random text")
numbers = torch.randint(1000, 60000, (40,), generator=torch.Generator().manual_seed(0)).tolist()
attention = model.run([model.tokens.start] + numbers + numbers)[0]
print(f"  {100 * float(attention[:, :, 1:, 0].mean()):.0f}%")

print("\nSpelled out: where the last 'r' of the question looks (layer 1, head 10)")
words, attention, _, _ = look("How many r's are in the word strawberry? s t r a w b e r r y. Count each r")
first = words.index("?") + 1
print("  " + " ".join(f"{words[i].strip()}:{100 * float(attention[0, 9, -1, i]):.0f}%" for i in range(first, first + 10)))
