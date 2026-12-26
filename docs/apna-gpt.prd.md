<!--
Copyright (c) 2026 Gautam Shakya
Part of apna_gpt, built on nanoGPT by Andrej Karpathy (MIT License).
-->

# Apna GPT

## Problem
AKTU students revising Cloud Computing need quick, correct answers to exam-style questions from their own course notes. General chatbots answer outside the syllabus, and the base GPT-2 model gives off-topic or made-up answers about the subject. Apna GPT should be a GPT-2-class model that answers these questions well, and it must work well enough to show in AI engineer interviews.

## Evidence
- Base GPT-2 (124M) gives poor answers to questions like "What is PaaS?" compared with the fine-tuned model in `out-qa/` (observed by the owner while testing `chat.py`).
- Assumption: other AKTU students would use it for revision. Needs validation by having 5 classmates try the demo.
- Assumption: interviewers value a measured comparison with GPT-2 more than a demo alone. Needs validation in mock interviews.

## Users
- **Primary**: Gautam Shakya, showing the project to recruiters and interviewers for AI engineer roles.
- **Secondary**: AKTU B.Tech students revising Cloud Computing before exams.
- **Not for**: general chat, coding help, or subjects outside the notes.

## Hypothesis
We believe **a GPT-2 (124M) model fine-tuned on the Cloud Computing notes and instruction-tuned on 300+ question-answer pairs** will **answer syllabus questions clearly and correctly** for **AKTU students and interviewers trying the demo**.
We'll know we're right when **Apna GPT beats base GPT-2 on a held-out set of AKTU questions, and the improvement is shown with numbers and a loss curve in the README**.

## What "as good as GPT-2" means here
- **Same architecture as GPT-2 124M**: 12 layers, 12 heads, 768 embedding size, 1024 context, GPT-2 tokenizer.
- **Starts from OpenAI's GPT-2 weights**, so general English stays at GPT-2 level.
- **Better than GPT-2 on this subject**: lower validation loss on the notes, and higher scores on held-out AKTU questions.
- **Not the goal**: training GPT-2 from scratch on internet-scale text. That needs far more GPU time than a free Colab T4 gives.

## Success Metrics
| Metric | Target | How measured |
|---|---|---|
| Q&A pairs in the dataset | 300 or more | Count lines in the Q&A dataset |
| Held-out AKTU question score | At least 2× base GPT-2 | Same questions to both models, scored 0–2 by a rubric; no question appears in training |
| Validation loss on the notes | Lower than base GPT-2 | Evaluate both models on the same validation split |
| Answers that stay on topic | 80% or more | Manual check of 30 held-out answers |
| Demo works for someone else | Opens and answers in under 10 seconds | A classmate tries the public demo link |

## Scope
**MVP**: a fine-tuned GPT-2 124M that answers AKTU Cloud Computing questions better than base GPT-2, with a fair comparison, a loss-curve plot and a working public demo.

**Out of scope**
- Training a GPT-2-size model from scratch: needs paid multi-GPU time.
- Models bigger than gpt2-medium: gpt2-xl doesn't fit on a Colab T4.
- Other subjects: add them only after Cloud Computing works well.
- User accounts, chat history, payments, mobile app: not needed to show the model works.

## Delivery Milestones
<!-- Business outcomes, not engineering tasks. /plan turns each into a plan. -->
<!-- Status: pending | in-progress | complete -->

| # | Milestone | Outcome | Status | Plan |
|---|---|---|---|---|
| 1 | Fair test set | A held-out set of AKTU questions with a scoring rubric, and a script that scores any model on it, including base GPT-2 (done: `data/eval/test.jsonl`, `scripts/eval_test.py`; first scores: base GPT-2 0.10 / 2, `out-pdf` 0.53 / 2, on topic 10% vs 37%) | complete | `.claude/plans/fair-test-set.plan.md` |
| 2 | Bigger Q&A dataset | 300+ question-answer pairs taken from the notes and AKTU previous-year papers, kept separate from the test set | pending | — |
| 3 | Better training | Loss is counted only on answer tokens; retraining improves the test score over the current model | pending | — |
| 4 | Results in the README | A loss-curve plot and a table comparing Apna GPT with base GPT-2 | pending | — |
| 5 | Stronger answers | gpt2-medium trained with LoRA, and answers grounded by searching the notes; kept only if the test score improves | pending | — |
| 6 | Polished demo | Updated public demo with sample questions, plus a short "how it works" section for interviewers | pending | — |

## Open Questions
- [ ] Which AKTU previous-year papers will the test set and Q&A pairs come from?
- [ ] Who scores the held-out answers: the owner by hand, or a script with a rubric?
- [ ] Is a free Colab T4 enough for gpt2-medium with LoRA, or does milestone 5 need a paid GPU?
- [ ] Should the public demo be the in-browser version, the Gradio app, or both?

## Risks
| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| The model memorises answers instead of learning the subject | High | High | Keep test questions out of training data; check reworded questions too |
| The notes are too small, so answers repeat or stop early | Medium | High | Grow the Q&A data first, and compare against search over the notes |
| Colab runs out of time or memory | Medium | Medium | Use `float16`, `compile=False`, small batches and frequent checkpoints |
| Credit for nanoGPT is lost during changes | Low | High | Keep Karpathy's MIT notice and README credits, as CLAUDE.md requires |
| The two Q&A prompt templates drift apart | Medium | Medium | Add a test that checks they match |

## Rules for whoever builds this
Follow `CLAUDE.md` in this folder: keep Karpathy's credits, don't edit `lecture/`, explain each change in plain words, check code on CPU here and train on Colab.

---
*Status: DRAFT — requirements only. Implementation planning pending via /plan.*
