# CLAUDE.md — apna_gpt

Project owner: **Gautam Shakya** (B.Tech IT, SRMSCET Bareilly, AKTU, 2023–2027). Target: AI engineer roles. This is a portfolio project, so explain changes clearly; the owner wants to understand the code, not just have it work.

## What this project is
GPT-2 (124M) fine-tuned on Cloud Computing course notes and instruction-tuned on question-answer pairs, built on Andrej Karpathy's nanoGPT (MIT). `lecture/` holds Karpathy's original lecture code (bigram and small char-level GPT) for learning. Full background, plan and reasoning are in README.md sections 1–4.

## Rules
- **Keep Karpathy's MIT copyright notice** in LICENSE and keep the credits in README.md. Never present his code as the owner's. New files get the header: `Copyright (c) 2026 Gautam Shakya` / `Part of apna_gpt, built on nanoGPT by Andrej Karpathy (MIT License).`
- Do not edit files in `lecture/`; they are the reference lecture code.
- Prefer small, readable changes to `model.py` / `train.py`; if you change them, note it in README.md section 2.
- Training needs a GPU. This machine may not have one: write and check code here, train on Google Colab (T4, 16 GB, no bfloat16 → `dtype='float16'`, `compile=False`). `gpt2-xl` does not fit on a T4; `gpt2` and `gpt2-medium` do.
- Any data split must be longer than `block_size`, or `train.py` crashes in `get_batch`.
- The Q&A prompt template is defined twice and must match: `data/qa/prepare.py` and `chat.py` (`PROMPT_TEMPLATE`).

## Commands
```bash
pip install -r requirements.txt
python data/notes/prepare.py && python train.py config/finetune_notes.py      # GPT-2 on notes
python data/qa/prepare.py    && python train.py config/finetune_qa.py         # instruction tuning
python chat.py --out_dir=out-qa --question="What is PaaS?"
python chat.py --init_from=gpt2 --question="What is PaaS?"                     # baseline
python app.py out-qa                                                           # Gradio demo (add --share for a public link)
python data/pdf/prepare.py notes.pdf   # PDF -> data/pdf/qa_pdf.jsonl + train/val (app.py 'Teach from PDF' tab runs this, then trains to out-pdf/)
python data/pdf/prepare.py --test      # self-test of the pair maker
python pdf_search.py                   # self-test of PDF question answering (search)
python scripts/eval_test.py out-pdf     # score a model on the 30 held-out questions in data/eval/test.jsonl (or: gpt2)
python scripts/eval_test.py --test      # self-test: scoring rule, key terms, prompt templates match
python scripts/export_onnx.py                    # model -> web/model/ for the browser version (web/index.html)
python scripts/deploy_space.py <user>/apna_gpt   # free static Space from web/ (after: hf auth login)
python data/notes_char/prepare.py && python train.py config/train_notes_char.py  # char model from scratch
# CPU quick test: add --device=cpu --compile=False --dtype=float32 --max_iters=20
```
Any config value can be overridden on the command line: `--key=value`.

## Layout
- `model.py`, `train.py`, `sample.py`, `configurator.py`: nanoGPT (Karpathy).
- `chat.py`, `app.py`, `config/finetune_notes.py`, `config/finetune_qa.py`, `config/train_notes_char.py`, `data/notes*/`, `data/qa/`, `data/pdf/`, `pdf_search.py`, `scripts/`, `web/`, `notebooks/`: owner's additions.
- Checkpoints go to `out-*/ckpt.pt` (git-ignored).

## Next tasks (from README roadmap)
1. Grow `data/qa/qa.jsonl` to 300+ pairs (AKTU previous-year questions answered from the notes).
2. Loss masking: only compute loss on answer tokens (use target -1, which `F.cross_entropy(..., ignore_index=-1)` in model.py already ignores).
3. Loss-curve plot script for the README results section.
4. LoRA for gpt2-medium; RAG over the notes. (Spaces deploy is done: static, in-browser.)
