"""Chapter 7: is a decision better when the model gives its verdict last, not first?

Each question compares two invented phone contracts. Arithmetic settles which one costs less.
"""
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
sys.stdout.reconfigure(encoding="utf-8")

from lmstudio import chat

MODEL = "qwen2.5-14b-instruct"
DECISIONS = int(sys.argv[1]) if len(sys.argv) > 1 else 40
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 2026
WAYS = {
    "verdict first": "Start your reply with one word, MINE or NEW, and then explain why.",
    "verdict last": ("First work out the total cost of my contract, one step at a time. Then do the same for the new one. "
                     "Then compare them. Finish with a last line that is only one word, MINE or NEW."),
}


def deal(rng):
    months, free = 24, rng.choice([0, 2, 3, 4])
    return {"monthly": rng.randint(14, 38), "upfront": rng.choice([0, 20, 45, 60, 99]), "free": free,
            "rise": rng.choice([0, 2, 3, 4]), "months": months}


def cost(d):
    """The rise applies from month 13. Free months come at the start."""
    return d["upfront"] + (12 - d["free"]) * d["monthly"] + 12 * (d["monthly"] + d["rise"])


def words(d):
    """Spell out each stretch of months, so there's only one way to read the deal."""
    parts = [f"£{d['upfront']} to pay at the start" if d["upfront"] else "nothing to pay at the start"]
    if d["free"]:
        parts.append(f"months 1 to {d['free']} are free")
    if d["rise"]:
        parts += [f"£{d['monthly']} a month for months {d['free'] + 1} to 12", f"£{d['monthly'] + d['rise']} a month for months 13 to 24"]
    else:
        parts.append(f"£{d['monthly']} a month for months {d['free'] + 1} to 24")
    return ", ".join(parts)


rng = random.Random(SEED)
right, decisions = dict.fromkeys(WAYS, 0), []
while len(decisions) < DECISIONS:
    mine, new = deal(rng), deal(rng)
    gap = cost(mine) - cost(new)
    wanted = len(decisions) % 2 == 0  # half the right answers are NEW
    if 15 <= abs(gap) <= 120 and (gap > 0) == wanted:
        decisions.append((mine, new, gap))

print(f"{MODEL}, {DECISIONS} decisions, seed {SEED}, temperature 0", flush=True)
for number, (mine, new, gap) in enumerate(decisions, 1):
    truth = "NEW" if gap > 0 else "MINE"
    row = f"  {number:3}  mine £{cost(mine)}, new £{cost(new)}, truth {truth:4}"
    for way, how in WAYS.items():
        prompt = (f"My phone contract: {words(mine)}.\nA new one: {words(new)}.\n"
                  f"Which one costs less in total over the 24 months? {how}")
        reply = chat(MODEL, prompt, 700, temperature=0)["content"].strip()
        found = re.findall(r"\b(MINE|NEW)\b", reply)
        said = (found[0] if way == "verdict first" else found[-1]) if found else "?"
        right[way] += said == truth
        row += f"   {way}: {said}{'' if said == truth else ' x'}"
        if number <= 2 or said != truth:  # keep the full reply for two examples and every mistake
            row += f"\n--- {way}\n{reply}\n---\n"
    print(row, flush=True)
print()
for way, n in right.items():
    print(f"  {way}: {n}/{DECISIONS} right")
