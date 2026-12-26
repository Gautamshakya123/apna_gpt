# Plan: Fair test set

**Source PRD**: docs/apna-gpt.prd.md
**Selected Milestone**: 1 — Fair test set
**Complexity**: Small (2 new files, 1 docs line; about 2 hours including two CPU eval runs)

## Summary
Write 30 held-out AKTU-style Cloud Computing questions, each with a short reference answer and the key terms a good answer must mention. One script asks any model (a checkpoint folder or plain `gpt2`) all 30, scores each answer 0–2 by key-term coverage, and saves the answers for a hand check. It refuses to run if any test question is also in the training data.

## Rubric (0–2 per question)
| Score | Meaning | Automatic rule |
|---|---|---|
| 2 | Correct and covers the main points | At least 60% of the question's key terms appear in the answer |
| 1 | On topic but partial | At least 25% of key terms appear |
| 0 | Wrong, off topic, or empty | Fewer than 25% |

- **Reported numbers:** mean score out of 2, and "on topic" = share of answers scoring 1 or more (the PRD's 80% metric).
- **Hand check:** answers are saved to a file, so the owner can read them and correct any score the keyword rule gets wrong. This answers the PRD's open question "who scores": the script scores, the owner spot-checks.

## Patterns to Mirror
| Category | Source | Pattern |
|---|---|---|
| Header + naming | `scripts/ask_test.py:1-9` | Docstring with the copyright lines and a usage line; scripts live in `scripts/` with `snake_case` names |
| Model loading | `scripts/ask_test.py:10-13`, `chat.py:32` | `sys.path` insert, then `from chat import load_model, answer`; `load_model(out_dir, init_from='gpt2')` gives base GPT-2 |
| Fair sampling | `scripts/ask_test.py:23` | `torch.manual_seed(1337)` before each question, so both models get the same randomness |
| Data format + errors | `data/qa/prepare.py:35-42` | `.jsonl`, one object per line, blank lines skipped, `sys.exit(f"{file} line {n}: ...")` on a bad row |
| Tests | `pdf_search.py:76-85` | A `_self_test()` of plain `assert`s, run by a flag; no test framework in the project |
| Logs | `logs/` folder | Run outputs are saved there and committed |

## Files to Change
| File | Action | Why |
|---|---|---|
| `data/eval/test.jsonl` | CREATE | 30 rows `{"question", "reference", "keywords"}`, 6 per syllabus unit, reworded so none match `data/qa/qa.jsonl` |
| `scripts/eval_test.py` | CREATE | Leak check, ask all 30, score, print the summary, save answers to `logs/eval_<model>.jsonl` |
| `CLAUDE.md` | UPDATE | Add the two eval commands to the Commands block |

Not touched: `model.py`, `train.py`, `chat.py`, `lecture/`, and `data/qa/prepare.py`, so the current models and training stay as they are.

## Tasks
### Task 1: Write the 30 test questions
- **Action**: 6 questions per unit of `data/notes/raw/cloud_computing_notes.md`, in AKTU exam wording ("Explain…", "Differentiate…", "What are the advantages of…"). Each gets a 1–3 sentence reference answer from the notes and 3–6 lowercase key terms.
- **Mirror**: the `data/qa/qa.jsonl` row format.
- **Validate**: the leak check in task 2 passes, so no question repeats a training question.

### Task 2: Write `scripts/eval_test.py`
- **Action**:
  - `python scripts/eval_test.py out-pdf` or `python scripts/eval_test.py gpt2`.
  - Load and validate `test.jsonl`, exiting with the file and line number on a bad row.
  - **Leak check:** exit if any test question, lowercased with punctuation removed, also appears in `data/qa/qa.jsonl`.
  - For each question: set the seed, call `answer(model, q, device, temperature=0.7)`, score it with `score(answer, keywords)`.
  - Print each question's score, then the mean (out of 2) and the on-topic %.
  - Write `logs/eval_<model>.jsonl` with the question, answer, score and key terms hit.
- **Mirror**: `scripts/ask_test.py` for loading; `data/qa/prepare.py` for errors.
- **Validate**: `python scripts/eval_test.py --test` passes.

### Task 3: Self-test (`--test`)
- **Action**: `assert`s that cover:
  - full, partial and no key-term coverage give 2, 1 and 0;
  - matching ignores case;
  - an empty answer scores 0;
  - `chat.PROMPT_TEMPLATE == data/qa/prepare.PROMPT_TEMPLATE`. This also covers the PRD risk "the two Q&A prompt templates drift apart".
- **Mirror**: `pdf_search.py:_self_test`.
- **Validate**: it prints `self-test passed` and runs in under a second without loading a model.

### Task 4: Baseline runs and docs
- **Action**: run the script on `gpt2` and on `out-pdf` (the current best model), on CPU. That's about 30 × 5–10 s, roughly 5 minutes per model. Keep both log files and add the commands to CLAUDE.md.
- **Validate**: both runs finish and print a mean score; I report the two numbers to you.

## Validation
```bash
D:/notesgpt-venv/Scripts/python.exe scripts/eval_test.py --test
D:/notesgpt-venv/Scripts/python.exe scripts/eval_test.py gpt2
D:/notesgpt-venv/Scripts/python.exe scripts/eval_test.py out-pdf
```

## Risks
| Risk | Likelihood | Mitigation |
|---|---|---|
| These aren't real AKTU previous-year questions, so the test is AKTU-style only | High | Each row can be swapped for a real paper question later; the leak check still protects it. This is the PRD's open question 1, so it needs your papers |
| Keyword scoring rewards keyword-stuffing and misses correct answers in other words | Medium | Answers are saved for a hand check, and the README will say it's an automatic score |
| A reworded test question is still close to a training one, so it measures memory | Medium | The leak check only catches exact matches, so I also read each new question against `qa.jsonl` while writing it |
| `out-pdf` also trained on the OS test PDF, not just Cloud Computing | Low | It doesn't affect a Cloud Computing test; noted in the results |
| 30 questions is a small sample, so one answer moves the mean by about 0.07 | Medium | The same 30 questions and fixed seeds are used for every model, so the comparison is fair even if noisy |

## Acceptance
- [x] 30 test rows, 6 per unit, none in `qa.jsonl`
- [x] `--test` passes
- [x] Base GPT-2 and `out-pdf` both scored, logs saved
- [x] Patterns mirrored, no new dependencies
