# How Many R's in Strawberry?

Some of the world's most capable AI systems couldn't count the *r*'s in *strawberry*. They could solve calculus. They got this wrong, and they were sure about it.

This free book explains why. It also uses that one silly question as a keyhole, to look inside the strange and fascinating world of large language models (LLMs), the technology behind AI chatbots. Companies are spending billions on it. Wall Street is betting trillions on it. It still tripped over a fruit.

It's for anyone curious. You don't need maths, computing or science.

**[See what's inside](https://softwareinterviews.com/strawberry/)**, or go straight to it:

- **[PDF](https://github.com/SoftwareInterviews/how-many-r-in-strawberry/releases/latest/download/how-many-r-in-strawberry.pdf):** best on a computer or tablet, and for printing.
- **[EPUB](https://github.com/SoftwareInterviews/how-many-r-in-strawberry/releases/latest/download/how-many-r-in-strawberry.epub):** best on an e-reader or phone. Opens in Books on an iPhone.
- **[Podcast](https://github.com/SoftwareInterviews/how-many-r-in-strawberry/releases/latest/download/how-many-r-in-strawberry-podcast.mp3):** a 21-minute chat about the book, by two AI voices made with Google's NotebookLM. Neither has ever tasted a strawberry.

Found a mistake in the book or the code? Please [open an issue](https://github.com/SoftwareInterviews/how-many-r-in-strawberry/issues).

## The code behind the book

The book makes a lot of small claims: how a word is cut into tokens, what a model expects to come
next, how often it miscounts letters. These are the experiments behind them, in folders by chapter,
so you can check them or try your own. Each `results*.txt` file is a saved record of what happened.

## Start here

No model or graphics card needed:

```
pip install -r requirements.txt
python ch02/tokens.py
```

It shows how GPT-2, GPT-4 and GPT-4o cut up *strawberry* and other words. The first run downloads
OpenAI's published tokenizers.

## The experiments

| Script | What it shows | Needs |
|---|---|---|
| `ch01/ask.py` | The strawberry question asked 15 times, then "Are you sure?" 20 times | LM Studio |
| `ch02/tokens.py` | Checks the token splits, numbers and counts in the chapter, and shows how *unhappiness* is glued together | Nothing extra |
| `ch03/next_token.py` | Next-token chances for the fridge, *Once upon a*, Paris and strawberry | LM Studio |
| `ch03/is_or_are.py` | The strawberry question asked 100 times, and how *There are* or *There is* changes the number | LM Studio |
| `ch03/capital_r.py` | Whether asking about R or r changes the answer | LM Studio |
| `ch04/embeddings.py` | Neighbours of *strawberry*, king − man + woman, and whether a word's vector gives away its R's | Llama file |
| `ch05/attention.py` | Where *bank* looks, the two banks parting, an induction head, the spelled-out strawberry | Llama file |
| `ch05/trophy.py` | The trophy and suitcase puzzle on a larger model | LM Studio |
| `ch05/question_first.py` | Whether the question should go before or after a long page | LM Studio |
| `ch06/tiny_model.py` | A tiny model learning to write, then memorising. Add `learning-rates` to compare three | A GPU helps |
| `ch06/quantize.py` | Rounding a model's weights until it breaks | Llama file |
| `ch07/counting.py` | Counting letters four ways, from a straight answer to checking each letter | LM Studio |
| `ch07/multiplying.py` | Three-digit multiplication, blurted out and then worked out | LM Studio |
| `ch07/verdict_last.py` | Phone contracts compared with the verdict first, then with the verdict last | LM Studio |
| `ch07/reasoning.py` | A reasoning model thinking about the strawberry before it answers | LM Studio |
| `ch07/regular_vs_reasoning.py` | A regular model and a reasoning model asked the same plain questions, with no advice on how to work | LM Studio |
| `ch08/confidence.py` | How sure the model is against how often it's right, and a novel that doesn't exist | LM Studio |
| `ch08/calibration.py` | Whether "90% sure" means right nine times in ten, over 160 sums | LM Studio |
| `ch08/making_things_up.py` | Invented books, permission not to know, answering from notes, and backing down | LM Studio |
| `ch08/summaries.py` | Whether a short summary keeps the one condition that matters | LM Studio |
| `ch09/tool_use.py` | A letter-counting tool and the loop that makes a model an agent | LM Studio |
| `ch09/tool_repeats.py` | How often the model passes on the tool's answer, by wording | LM Studio |
| `ch09/injection.py` | A web page with an instruction planted in it | LM Studio |
| `ch09/retrieval.py` | Searching the book by meaning and by shared words | LM Studio, the book's chapters |
| `ch09/rag_answer.py` | Answering questions about the book with and without looking them up | LM Studio, the book's chapters |
| `ch10/scaling.py` | What more text and more parameters do for the tiny model | A GPU helps |

`ch07/results-chatbots.txt` is different. It's a record of trick questions typed by hand into
ChatGPT, Gemini, Grok and Perplexity.

## What you need

- **LM Studio:** load Qwen2.5-14B-Instruct (Q4_K_M) with the identifier `qwen2.5-14b-instruct`
  and start the local server on port 1234. `ch07/reasoning.py` uses DeepSeek-R1-Distill-Llama-8B,
  with the identifier `deepseek-r1-distill-llama-8b`, and `ch07/regular_vs_reasoning.py` is run once with each. To try another model, pass its identifier:
  `python ch03/next_token.py other-model`.
- **Llama file:** Llama 3.2 1B Instruct as an 8-bit (Q8_0) GGUF. It's found automatically in
  LM Studio's default models folder. Otherwise, set `LLAMA_GGUF` to its path.
- **The book's chapters:** the two search experiments read the chapters as Markdown, which aren't
  in this repo. Set `BOOK_CHAPTERS` to a folder of your own, with `01-name/chapter.md` to
  `08-name/chapter.md`. They also need `text-embedding-nomic-embed-text-v1.5` in LM Studio.

## Good to know

- **These are small tests on one or two small models.** They show how something can happen, not how
  often it happens in the big commercial chatbots. The letter-counting test has only 12 words,
  and the multiplication test has 15 questions per row.
- **Your numbers may differ a little.** Many answers involve chance, and the chatbots change all the time.
- **The tiny model won't write exactly the same text twice.** GPU sums can be added up in a
  slightly different order each time, and over hundreds of steps those tiny differences grow.
  `results-book-run.txt` is the run the book quotes. The `-rerun` files are from a second one.
- **Chapter 1's size was counted from the book's own source file,** which isn't in this repo: 1,893 words,
  11,097 characters, and 2,477 tokens with GPT-4's tokenizer (29 December 2026). Chapter 2 rounds these.
- **LM Studio's repeat penalty is switched off.** By default, it nudges a model away from words it has
  already used, which changes letter counting a lot. The saved results in `ch05` and `ch08`, and those for
  `injection.py` and `rag_answer.py` in `ch09`, are from first runs made with it on. `ch08/confidence.py` and
  the other tests that read chances can't switch it off for the words the model picks.
- **What the server did last matters.** LM Studio reuses its working from the last question, and that can
  shift the chances a lot. The tests in `ch01` and `next_token.py` and `is_or_are.py` in `ch03` ask something
  unrelated before each try to clear it. The others don't.
- **How you ask matters.** In `ch07/counting.py`, the first "work it out" prompt didn't help at
  all, and a more careful one was added afterwards. Both are kept.
- **Some scoring was checked by hand.** In `ch08/summaries.py`, the script marks one correct answer as
  wrong because the model replied in Chinese. The note at the end of the results file explains it.
- In `ch10/scaling.py`, every model reads one tiny text, so the larger ones run out of things to
  learn. Real scaling studies grow the text and the model together.
- `common/llama.py` splits text with a simplified tokenizer, which is fine for the plain
  sentences used here but isn't Llama's real one.

## Licence

The code is under the [MIT License](LICENSE). `ch06/training_text.txt` and `ch06/passage.txt` are
from an early version of the book, and like the book they're under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
