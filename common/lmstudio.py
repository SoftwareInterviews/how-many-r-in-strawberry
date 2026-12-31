"""Talk to a model served by LM Studio, and see its next-token probabilities."""
import json
import math
import random
import urllib.request

SERVER = "http://127.0.0.1:1234/v1"  # "localhost" adds about two seconds a call on Windows
NO_PENALTY = 1.0  # LM Studio's default, 1.1, discourages words already used, which changes the answers.
# The "responses" address below ignores this setting. The chances it reports are the model's own, but the
# token it picks still feels the penalty.


def post(path, body):
    request = urllib.request.Request(f"{SERVER}/{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(request, timeout=600))


def start_fresh(model):
    """Ask something unrelated, so the server can't reuse its saved work on the last question.

    Reused work shifts the chances: "no" after "There are" moved between 7% and 66% without this.
    It helps, but it isn't a full cure. Other settings, such as how many questions LM Studio can take
    at once, still move that figure. A question this finely balanced tips on tiny rounding differences.
    """
    chat(model, [{"role": "system", "content": f"Note {random.random()}."}, {"role": "user", "content": "Name a river."}], 1)


def chat(model, messages, max_tokens=300, temperature=1.0, **extra):
    """Send a conversation, or a single question, and return the reply message."""
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
            "repeat_penalty": NO_PENALTY, **extra}
    return post("chat/completions", body)["choices"][0]["message"]


def answer_with_confidence(model, question, max_tokens=12):
    """Return the most likely answer, and the probability the model gave it (all its tokens multiplied)."""
    reply = post("responses", {
        "model": model, "input": question, "max_output_tokens": max_tokens, "temperature": 0,
        "include": ["message.output_text.logprobs"], "top_logprobs": 1,
    })
    content = reply["output"][0]["content"][0]
    return content["text"].strip(), math.exp(sum(t["logprob"] for t in content["logprobs"]))


def next_tokens(model, question, answer_so_far=None, max_tokens=4, top=12):
    """Return [(token, percent), ...] for the first token the model writes.

    If answer_so_far is given, the model continues that text instead of starting a new answer.
    """
    messages = [{"role": "user", "content": question}]
    if answer_so_far is not None:
        messages.append({"role": "assistant", "content": answer_so_far})
    reply = post("responses", {
        "model": model, "input": messages, "max_output_tokens": max_tokens, "temperature": 1.0,
        "include": ["message.output_text.logprobs"], "top_logprobs": top,
    })
    first = reply["output"][0]["content"][0]["logprobs"][0]
    # LM Studio puts the token it drew first, so sort by probability.
    ranked = sorted(first["top_logprobs"], key=lambda t: -t["logprob"])
    return [(t["token"], 100 * math.exp(t["logprob"])) for t in ranked]


def show(title, tokens, limit=10):
    print(title)
    for token, percent in tokens[:limit]:
        print(f"  {percent:6.2f}%  {token!r}")
    print()
