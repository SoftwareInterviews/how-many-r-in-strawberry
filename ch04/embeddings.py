"""Chapter 4: neighbours, directions and hidden letters in the embedding table of Llama 3.2 1B."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
from llama import GGUF, Tokens, find_file

gguf = GGUF(find_file())
tokens = Tokens(gguf.meta)
table = gguf.load("token_embd.weight").numpy()
unit = table / (np.linalg.norm(table, axis=1, keepdims=True) + 1e-9)
row = lambda word: tokens.id[" " + word]
alike = lambda a, b: float(unit[row(a)] @ unit[row(b)])
print("Table:", table.shape, "| strawberry is token", row("strawberry"), "|", table[row("strawberry")][:5].round(3))

print("\nCloseness")
for word, others in {
    "strawberry": "raspberry berry peach tomato straw cherry fruit cream invoice red",
    "dog": "dogs canine puppy cat", "hot": "cold warm",
}.items():
    print(f"  {word}:", {o: round(alike(word, o), 2) for o in others.split()})
print("  dog and its Chinese equivalent:", round(float(unit[row("dog")] @ unit[tokens.id["\u00e7\u012d\u0139"]]), 2))

# Ordinary words: a space, then four or more lower-case letters
words = [i for i, t in enumerate(tokens.text[:128000])
         if t[:1] == " " and t[1:].isascii() and t[1:].isalpha() and t[1:].islower() and len(t) >= 5]
rng = np.random.default_rng(0)
a, b = rng.choice(np.array(words), (2, 30000))
print("  two random words:", round(float((unit[a] * unit[b]).sum(1).mean()), 2))

print("\nArithmetic with meanings")
for x, y, z in (("king", "man", "woman"), ("Paris", "France", "Italy")):
    target = table[row(x)] - table[row(y)] + table[row(z)]
    score = unit @ (target / np.linalg.norm(target))
    print(f"  {x} - {y} + {z}:", [(tokens.text[i], round(float(score[i]), 2)) for i in np.argsort(-score)[:4]])


def agreement(pairs):
    """Average cosine similarity between the steps from the first word of each pair to the second."""
    steps = np.array([table[row(q)] - table[row(p)] for p, q in pairs])
    steps /= np.linalg.norm(steps, axis=1, keepdims=True)
    return round(float((steps @ steps.T)[np.triu_indices(len(steps), 1)].mean()), 2)


plurals = [(w, w + "s") for w in "cat dog car king tree house book idea".split()]
gender = [("man", "woman"), ("king", "queen"), ("boy", "girl"), ("father", "mother"), ("brother", "sister")]
print("  plural steps agree:", agreement(plurals), "| gender steps agree:", agreement(gender), "| chance is about 0")

print("\nCan a word's letters be read from its vector?")
spelling = [tokens.text[i][1:] for i in words]
r_count = np.array([s.count("r") for s in spelling])
length = np.array([len(s) for s in spelling])
# Five folds. Words that share their first four letters stay together, so relatives never leak.
stems = np.array([s[:4] for s in spelling])
unique = np.unique(stems)
rng.shuffle(unique)
fold_of = {s: i % 5 for i, s in enumerate(unique)}
fold = np.array([fold_of[s] for s in stems])
X = unit[words] - unit[words].mean(0)


def readable(answer, use):
    """Balanced accuracy of a linear test, always on words it didn't learn from. 50% is a coin toss."""
    score = np.full(len(answer), np.nan)
    for k in range(5):
        train, test = use & (fold != k), use & (fold == k)
        yes = answer[train]
        weight = np.where(yes, 0.5 / yes.sum(), 0.5 / (~yes).sum()) * train.sum()
        A = np.c_[X[train], np.ones(train.sum())]
        left = (A * weight[:, None]).T @ A + np.eye(A.shape[1])
        solution = np.linalg.solve(left, (A * weight[:, None]).T @ np.where(yes, 1.0, -1.0))
        score[test] = np.c_[X[test], np.ones(test.sum())] @ solution
    said_yes, truth = score[use] > 0, answer[use]
    return 100 * (said_yes[truth].mean() + (~said_yes[~truth]).mean()) / 2, score


everyone, has_r = np.ones(len(words), bool), r_count > 0
accuracy, score = readable(has_r, everyone)
print(f"  {len(words):,} words. Has an R: {accuracy:.0f}% | right about strawberry: {score[words.index(row('strawberry'))] > 0}")
print(f"  One R or more: {readable(r_count > 1, has_r)[0]:.0f}%")
print(f"  One R or more, 8 to 10 letters: {readable(r_count > 1, has_r & (length >= 8) & (length <= 10))[0]:.0f}%")
print(f"  Shuffled answers, as a control: {readable(rng.permutation(has_r), everyone)[0]:.0f}%")

print("\nPositions for the map (two principal components)")
groups = {"fruit": "strawberry raspberry cherry peach banana apple lemon grape",
          "animals": "dog cat horse wolf puppy rabbit cow sheep",
          "office": "invoice contract receipt payment budget salary tax audit"}
chosen = [w for g in groups.values() for w in g.split()]
M = np.array([unit[row(w)] for w in chosen])
U, S, _ = np.linalg.svd(M - M.mean(0), full_matrices=False)
print(f"  share of the differences kept: {100 * (S[:2] ** 2).sum() / (S ** 2).sum():.0f}%")
for w, (x, y) in zip(chosen, U[:, :2] * S[:2]):
    print(f"  {w:11} {x:6.3f} {y:6.3f}")
