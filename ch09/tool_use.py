"""Chapter 9: give the model a letter-counting tool, and run the loop that makes it an agent."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
sys.stdout.reconfigure(encoding="utf-8")

import json
import re

from lmstudio import chat
from words import QUESTIONS

MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5-14b-instruct"


def count_letter(word, letter):
    """The tool: one line of ordinary code."""
    return word.lower().count(letter.lower())


TOOLS = [{"type": "function", "function": {
    "name": "count_letter", "description": "Count how many times a letter appears in a word.",
    "parameters": {"type": "object", "required": ["word", "letter"],
                   "properties": {"word": {"type": "string"}, "letter": {"type": "string"}}}}}]


def agent(question, log=None, limit=4, temperature=0):
    """Ask, run any tool the model requests, show it the result, and repeat until it answers."""
    messages = [{"role": "user", "content": question}]
    for _ in range(limit):
        reply = chat(MODEL, messages, 120, temperature=temperature, tools=TOOLS)
        calls = reply.get("tool_calls") or []
        if not calls:
            return reply["content"].strip()
        messages.append({"role": "assistant", "content": reply.get("content") or "", "tool_calls": calls})
        for call in calls:
            result = count_letter(**json.loads(call["function"]["arguments"]))
            if log is not None:
                log.append(f"  model asks for: count_letter({call['function']['arguments']})\n  tool returns:   {result}")
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": str(result)})
    return "(gave up)"


if __name__ == "__main__":
    print(MODEL)
    for letter in "rR":  # the tool ignores the difference between r and R; the model doesn't
        steps = []
        question = f'How many {letter}\'s are in the word "strawberry"?'
        answer = agent(question, steps)
        print(f"\n  You: {question}\n" + "\n".join(steps) + f"\n  AI:  {answer}")
    print()

    right = 0
    for word, letter in QUESTIONS:
        used = []
        reply = agent(f'How many times does the letter "{letter}" appear in "{word}"? Finish with only the number.', used)
        numbers = re.findall(r"\d+", reply)
        ok = bool(numbers) and int(numbers[-1]) == word.count(letter)
        right += ok
        print(f"  {word:14}{letter}  {'right' if ok else 'WRONG'}  tool calls: {len(used)}")
    print(f"\n  right with the tool: {right}/{len(QUESTIONS)}")
