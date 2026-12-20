# apna_gpt

**A GPT-2 model that answers questions from any PDF you give it. I fine-tuned it on my Cloud Computing notes to learn exam-style answers.**

**▶ Live demo: [huggingface.co/spaces/gjufuygy/apna_gpt](https://huggingface.co/spaces/gjufuygy/apna_gpt)**: upload a PDF and ask questions about it. It runs in your browser, with nothing to install, and your PDF never leaves your device.

Built by **Gautam Shakya**, B.Tech Information Technology (2023–2027), Shri Ram Murti Smarak College of Engineering and Technology, Bareilly (AKTU).

Built on top of [nanoGPT](https://github.com/karpathy/nanoGPT) and the [nanogpt-lecture](https://github.com/karpathy/ng-video-lecture) code by Andrej Karpathy (MIT License). His code does the Transformer and the training loop. My work is the data pipeline, the instruction-tuning step, the chat and web demo, and the experiments listed below.

---

## Contents

1. [What this project does](#1-what-this-project-does)
2. [What I built (my contributions)](#2-what-i-built-my-contributions)
3. [How the project grew: from lecture code to apna_gpt](#3-how-the-project-grew-from-lecture-code-to-apna_gpt)
4. [What it can and cannot do](#4-what-it-can-and-cannot-do)
5. [Project structure](#5-project-structure)
6. [Quick start on Google Colab (free GPU)](#6-quick-start-on-google-colab-free-gpu)
7. [Step-by-step: every stage](#7-step-by-step-every-stage)
8. [Using your own notes](#8-using-your-own-notes)
9. [Common problems](#9-common-problems)
10. [Working on this project with Claude Code](#10-working-on-this-project-with-claude-code)
11. [Results](#11-results)
12. [Roadmap](#12-roadmap)
13. [Interview preparation](#13-interview-preparation)
14. [Credits and license](#14-credits-and-license)

---

## 1. What this project does

A language model learns one thing: **predict the next token**. This project takes that idea through four levels:

| Level | Model | What it learns | Result |
|---|---|---|---|
| 0 | Bigram (`lecture/bigram.py`) | Next character from the current character only | Gibberish |
| 1 | Small GPT from scratch (`lecture/gpt.py`, `config/train_notes_char.py`) | Next character from up to 256 previous ones, using self-attention | Text that *looks* right but means nothing |
| 2 | GPT-2 fine-tuned on notes (`config/finetune_notes.py`) | Writing style and vocabulary of my Cloud Computing notes | Fluent text about cloud topics |
| 3 | GPT-2 instruction-tuned on Q&A (`config/finetune_qa.py`) | To **answer a question and then stop** | A small Cloud Computing question-answering bot |

Level 3 is the main result: `python chat.py` or `python app.py` lets you ask *"What is the difference between IaaS and PaaS?"* and get an answer.

## 2. What I built (my contributions)

Everything below is new in this repository (not in Karpathy's code):

- **Merged the lecture code and nanoGPT** into one project, so the path from a bigram model to GPT-2 can be followed in one place (`lecture/` plus the nanoGPT files).
- **Notes data pipeline** (`data/notes/prepare.py`): reads `.txt`, `.md` and `.pdf` notes, cleans them, tokenizes with GPT-2's BPE tokenizer, and makes sure the validation split is never shorter than the context window (otherwise `train.py` crashes on small datasets).
- **Character-level pipeline** (`data/notes_char/prepare.py`): trains the lecture-style model from scratch on the same notes.
- **Instruction-tuning dataset and pipeline** (`data/qa/qa.jsonl`, `data/qa/prepare.py`): 63 Cloud Computing question-answer pairs (8 added later, 4 of them about who built it), a fixed prompt template, `<|endoftext|>` after each answer so the model learns when to stop, and validation on *held-out questions*.
- **Study notes** (`data/notes/raw/cloud_computing_notes.md`): Cloud Computing notes covering the five AKTU units.
- **Configs sized for a free Colab T4 GPU** (`config/finetune_notes.py`, `config/finetune_qa.py`, `config/train_notes_char.py`). The original fine-tune config uses GPT-2 XL (1.5B parameters), which does not fit on a free GPU.
- **`chat.py`**: terminal Q&A that stops generating at `<|endoftext|>`, and can also run base GPT-2 for a before/after comparison.
- **`app.py`**: Gradio web demo with two tabs: **Ask**, and **Teach from PDF** (upload a PDF, auto-make question-answer pairs, train the model on them from the browser).
- **Answer any question from a PDF** (`pdf_search.py`): splits the PDF into sentences and finds the passage that best answers a question (keyword search where rare words count more, so *why / how / explain* questions work too). The Ask tab shows that passage above the model's own answer. Self-test: `python pdf_search.py`.
- **Runs in the browser** (`scripts/export_onnx.py`, `web/index.html`): the trained model is exported to ONNX and compressed to int8 (125 MB, same answers as PyTorch), then runs on the visitor's own device with onnxruntime-web. The page reads PDFs with pdf.js and uses a JavaScript port of `pdf_search.py`, so no server is needed.
- **Hugging Face Spaces deploy** (`scripts/deploy_space.py`): uploads `web/` as a free static Space (Gradio Spaces now need a paid plan).
- **PDF-to-Q&A pipeline** (`data/pdf/prepare.py`): extracts text from a PDF, turns definition sentences (*"X is ..."*) into question-answer pairs, and builds a training set that also keeps the original pairs so the model doesn't forget them. Includes a self-test (`--test`).
- **`notebooks/NotesGPT_Colab.ipynb`**: the whole pipeline, cell by cell.
- **`scripts/ask_test.py`**: asks a checkpoint a fixed set of questions, three of them held out of training.
- **CPU-tested configs**: `train_notes_char.py` turns off `torch.compile` (it needs a C++ compiler), and `finetune_qa.py` keeps the last step (see Section 11).

## 3. How the project grew: from lecture code to apna_gpt

This section records how the project was planned, so the reasoning is not lost.

**Starting point.** I began with the code from Karpathy's lecture *"Let's build GPT: from scratch, in code, spelled out"*: `bigram.py`, `gpt.py`, the Tiny Shakespeare dataset (`input.txt`, about 1.1 MB, 65 characters) and a sample output (`more.txt`).

- `bigram.py` predicts the next character from a lookup table with no context. About 4K parameters.
- `gpt.py` is a decoder-only Transformer: token and position embeddings, 6 blocks of 6-head causal self-attention plus a feed-forward layer, pre-LayerNorm, residual connections and dropout. About 10.8M parameters, 256-character context. Validation loss drops from about 2.5 (bigram) to about 1.48.
- `more.txt` shows the result: correct play formatting and mostly real words, but no meaning.

**Key lesson.** Next-token prediction plus attention is enough to learn spelling, structure and format. It is *not* enough to learn facts or to follow instructions. A model that only continues text is not a chatbot.

**Why not just train bigger from scratch?** ChatGPT-style models learn from a large part of the internet, which costs far more than a student budget. The realistic path is:

1. Understand the lecture model fully (attention, causal mask, training loop).
2. Move to the full nanoGPT, which can **load OpenAI's pretrained GPT-2 weights**, so the model already knows English.
3. **Fine-tune** GPT-2 on my own data (notes) and **instruction-tune** it on question-answer pairs, so it learns to reply rather than continue.
4. Build a **demo** so anyone can try it.

**Lecture code vs nanoGPT**

| Lecture (`gpt.py`) | nanoGPT (`model.py`, `train.py`) | What changes |
|---|---|---|
| `Head` + `MultiHeadAttention` | `CausalSelfAttention` | One fused Q/K/V layer, Flash Attention |
| `FeedFoward` with ReLU | `MLP` with GELU | Same activation as GPT-2 |
| `GPTLanguageModel` | `GPT` | Loads GPT-2 weights, weight tying, temperature and top-k sampling |
| Loop at the end of the file | `train.py` | LR warmup and decay, mixed precision, gradient accumulation, checkpoints, multi-GPU |
| Characters as tokens | GPT-2 BPE via `tiktoken` | About 50K sub-word tokens |

**On ownership.** The base code is Karpathy's under the MIT License, which allows copying, changing and publishing as long as his copyright notice is kept. So this repository keeps his notice, credits him clearly, and puts my name on the parts I built. On a resume this is framed as *"built on nanoGPT"*, with my additions as the headline.

## 4. What it can and cannot do

**Can do**
- Train a character-level GPT from scratch on any text file.
- Load real GPT-2 (124M, or larger if the GPU allows) and generate English.
- Fine-tune GPT-2 on your own notes so it writes in that style and vocabulary.
- After Q&A instruction tuning, answer short Cloud Computing questions and stop at the end of the answer.
- Run as a terminal chat (`chat.py`) or a web demo (`app.py`).

**Cannot do**
- Be reliable. GPT-2 (124M) is small and can state wrong things confidently. Always check answers against the notes.
- Hold a multi-turn conversation. Each question is answered on its own.
- Know anything that is not in GPT-2's pretraining data or in my notes and Q&A pairs.
- Train large models from scratch on a free GPU.

## 5. Project structure

```
notesgpt/
├── README.md                  ← this file (Gautam Shakya)
├── CLAUDE.md                  ← project context for Claude Code
├── LICENSE                    ← MIT: Karpathy's notice + my additions
├── requirements.txt
│
├── lecture/                   ← Karpathy's lecture code (unchanged)
│   ├── bigram.py
│   ├── gpt.py
│   ├── input.txt              (Tiny Shakespeare)
│   ├── sample_output_more.txt (the original more.txt)
│   └── README_lecture.md
│
├── model.py                   ← nanoGPT: GPT model, loads GPT-2 weights
├── train.py                   ← nanoGPT: training loop
├── sample.py                  ← nanoGPT: free text generation
├── configurator.py, bench.py  ← nanoGPT helpers
├── README_nanoGPT.md          ← original nanoGPT README
│
├── chat.py                    ★ Q&A in the terminal
├── app.py                     ★ Gradio web demo (Ask + Teach from PDF)
├── pdf_search.py              ★ answers questions by finding the best passage in a PDF
├── config/
│   ├── finetune_notes.py      ★ GPT-2 on notes (Colab T4)
│   ├── finetune_qa.py         ★ GPT-2 on Q&A pairs (Colab T4)
│   ├── train_notes_char.py    ★ char-level GPT from scratch on notes
│   └── ... (original nanoGPT configs)
├── data/
│   ├── notes/
│   │   ├── raw/cloud_computing_notes.md  ★ put your notes here
│   │   └── prepare.py         ★
│   ├── notes_char/prepare.py  ★
│   ├── qa/
│   │   ├── qa.jsonl           ★ 63 question-answer pairs
│   │   └── prepare.py         ★
│   ├── pdf/prepare.py         ★ PDF → question-answer pairs (used by app.py)
│   └── shakespeare*, openwebtext/   (original nanoGPT data scripts)
├── scripts/ask_test.py       ★ fixed test questions for a checkpoint
├── scripts/export_onnx.py    ★ model → web/model/ (int8 ONNX parts) for the browser
├── scripts/deploy_space.py   ★ uploads web/ as a static Hugging Face Space
├── web/index.html             ★ the browser version (model runs on the visitor's device)
├── logs/                      ★ training logs and samples from the CPU runs
└── notebooks/
    └── NotesGPT_Colab.ipynb   ★ run everything on Colab
```
★ = written by Gautam Shakya.

## 6. Quick start on Google Colab (free GPU)

1. Open [colab.research.google.com](https://colab.research.google.com), upload `notebooks/NotesGPT_Colab.ipynb`.
2. **Runtime → Change runtime type → T4 GPU.**
3. Upload `notesgpt.zip` with the file panel (or clone your GitHub fork).
4. Run the cells top to bottom. Each fine-tune takes roughly 5–15 minutes on a T4.

Minimal version, in Colab cells:

```bash
!unzip -q notesgpt.zip -d /content
%cd /content/notesgpt
!pip install -q -r requirements.txt

!python data/qa/prepare.py
!python train.py config/finetune_qa.py
!python chat.py --out_dir=out-qa --question="What is PaaS?"
```

## 7. Step-by-step: every stage

Run all commands from the project root.

### Stage 0: the lecture models (understanding)
```bash
cd lecture
python bigram.py      # seconds, even on CPU
python gpt.py         # needs a GPU for reasonable speed
cd ..
```

### Stage 1: char-level GPT from scratch on the notes
```bash
python data/notes_char/prepare.py
python train.py config/train_notes_char.py
python sample.py --out_dir=out-notes-char --start="Cloud computing"
# on a laptop without GPU, add: --device=cpu --compile=False --dtype=float32
```
Expect cloud-flavoured gibberish: the notes are only about 11K characters, which is far too little to learn English from scratch. This is the point of the experiment: it shows **why pretraining matters**.

### Stage 2: plain GPT-2 (baseline, no training)
```bash
python chat.py --init_from=gpt2 --question="What is PaaS?"
```
GPT-2 writes fluent English but usually does not answer the question. It just continues the text.

### Stage 3: fine-tune GPT-2 on the notes
```bash
python data/notes/prepare.py
python train.py config/finetune_notes.py
python sample.py --out_dir=out-notes --start="Virtualization is" --dtype=float16
```

### Stage 4: instruction-tune GPT-2 on Q&A pairs
```bash
python data/qa/prepare.py
python train.py config/finetune_qa.py
python chat.py --out_dir=out-qa                       # interactive
python chat.py --out_dir=out-qa --question="Explain MapReduce."
```
Every training example looks like this:
```
### Question:
What is SaaS?

### Answer:
Software as a Service delivers complete software over the internet ...<|endoftext|>
```
`chat.py` sends the same template with an empty answer and stops at `<|endoftext|>`.

### Stage 5: web demo
```bash
pip install gradio pypdf
python app.py out-qa            # opens on http://127.0.0.1:7860
python app.py out-qa --share    # adds a public link (Colab, phone)
python app.py out-pdf           # start with the model last trained from a PDF
```
The **Teach from PDF** tab: upload a typed PDF → **Read PDF** (the Ask tab now quotes the best-matching passage for any question, and `data/pdf/prepare.py` makes training pairs) → **Train** (optional) (continues training the current model on those pairs plus `qa.jsonl`, saves to `out-pdf/`, then the Ask tab uses it). 50 steps take about 17 minutes on a CPU. The same thing from a terminal:
```bash
python data/pdf/prepare.py my_notes.pdf    # writes data/pdf/qa_pdf.jsonl (check/edit it) and train.bin/val.bin
```
Limits: the PDF answer is a quoted passage found by keywords, not a written summary; training only learns sentences shaped like definitions.

### Stage 6: put it online (free Hugging Face static Space)
Live demo: **https://huggingface.co/spaces/gjufuygy/apna_gpt**
```bash
pip install onnx onnxscript onnxruntime
python scripts/export_onnx.py                   # out-pdf/ckpt.pt -> web/model/ (int8 ONNX, 125 MB in 10 MB parts)
python -m http.server 8765 --directory web      # test it locally at http://localhost:8765
hf auth login                                   # once: "Log in with your browser"
python scripts/deploy_space.py <username>/apna_gpt
```
Hugging Face now charges for Gradio (Python) Spaces, so the online version is a plain web page: the visitor's
browser downloads the model once (then keeps it cached), reads the PDF locally and generates answers on the
device. Training is only in `app.py` on your own PC. The browser model has no KV cache, so it re-reads the
prompt for every new token; that is fine for short answers (a few seconds).

## 8. Using your own notes

- **Notes for style (Stage 3):** drop `.txt`, `.md` or `.pdf` files into `data/notes/raw/`. PDFs need `pip install pypdf`. Typed notes work far better than scanned PDFs.
- **Any subject, from the browser:** use the **Teach from PDF** tab (Stage 5).
- **Q&A pairs (Stage 4):** add lines to `data/qa/qa.jsonl`:
  ```json
  {"question": "What is a hypervisor?", "answer": "A hypervisor is ..."}
  ```
  AKTU previous-year questions with answers written from the notes are ideal. **More pairs matter more than anything else**: 63 is a demo, 300–1,000 is where answers get noticeably better.
- With much more data, raise `block_size` (128 → 256 or 512) in the config, and in `data/notes/prepare.py` for the notes.

## 9. Common problems

| Problem | Fix |
|---|---|
| `CUDA out of memory` | Use `init_from='gpt2'`, lower `batch_size`, or raise `gradient_accumulation_steps`. GPT-2 XL will not fit on a T4. |
| `bfloat16 is not supported` | Use `--dtype=float16` (already set in my configs). |
| `RuntimeError: random_ expects 'from' to be less than 'to'` | A data split is shorter than `block_size`. Add more data or lower `block_size`. |
| Train loss falls but val loss rises | Overfitting. Stop earlier (lower `max_iters`), add data, or raise `dropout`. Only the best checkpoint is saved. |
| Answers repeat or ramble | Lower `--temperature` (0.3–0.6), add more Q&A pairs. |
| `ckpt.pt not found` | Train the matching stage first; check `--out_dir`. |
| Colab deleted my model | Copy `out-*/` to Google Drive (last cells of the notebook). |
| `torch.compile` is slow / fails | `--compile=False` (already set). |

## 10. Working on this project with Claude Code

`CLAUDE.md` holds the project context, commands and rules, so Claude Code understands the project as soon as it opens the folder.

```bash
cd notesgpt
claude
```

Useful requests to start with:
- "Read CLAUDE.md and README.md, then explain model.py's CausalSelfAttention line by line and compare it with lecture/gpt.py."
- "Add 100 more Q&A pairs to data/qa/qa.jsonl from data/notes/raw/, in the same format."
- "Change data/qa/prepare.py and train.py so the loss is only computed on answer tokens (loss masking)."
- "Add LoRA fine-tuning so gpt2-medium fits on a T4."
- "Write a script that plots train and val loss from the training log and saves it as a PNG for the README."
- "Deploy app.py to Hugging Face Spaces."

GPU training still happens on Colab (or any GPU machine). Claude Code is for editing, debugging and extending the code.

## 11. Results

Trained on a laptop CPU (12 threads, no GPU) on 2026-12-20, `--device=cpu --dtype=float32`. Logs are in `logs/`. Each loss is from the checkpoint that was kept.

| Model | Steps | Train loss | Val loss | Notes |
|---|---|---|---|---|
| Lecture bigram (Shakespeare) | 3000 | 2.47 | 2.49 | 15 s on CPU. Gibberish, as expected |
| Lecture GPT (Shakespeare) | 5000 | ~1.1 | ~1.48 | from the lecture (not re-run) |
| Char GPT on notes (3.2M params, from scratch) | 1000 (best at 500) | 0.50 | 2.04 | ~15 min. Cloud words appear, sentences don't make sense |
| GPT-2 on notes | 100 (best at 25) | 1.57 | 3.29 | ~35 min. Fluent but wanders off-topic. Overfits after step 25 |
| GPT-2 on Q&A, kept best val | 20 | — | 2.30 | Right format, wrong facts, didn't know its creator |
| GPT-2 on Q&A, kept last step | 100 | **0.10** | 3.45 | ~35 min. Answers trained questions correctly, knows its creator |
| **+ Teach from PDF (current, `out-pdf`)** | +50, +30, +60 | **0.07** | 0.33 | Learned a 1-page Operating Systems PDF (9 auto-made pairs) and the new name *apna_gpt*. Still answers the Cloud Computing questions |

**Before vs after** (same question, `temperature=0.7`, seed 1337):

| Question | Base GPT-2 | apna_gpt (Q&A) |
|---|---|---|
| What is PaaS? | "PaaS is the online payment site for Bitcoin by using an encrypted, pre-paid, peer-to-peer (P2P) network..." | "Platform as a Service provides a platform for building and running applications without managing servers. The user manages only the application and data. Examples are Google App Engine and Heroku." |
| Explain MapReduce. | "I think we probably have a better idea about MapReduce here. You're probably thinking, 'Why bother with one of the more popular MapReduce extensions?'..." | "MapReduce processes large data in parallel. The map phase turns input splits into key-value pairs, the shuffle and sort phase groups values by key, and the reduce phase combines each group into the final result." |
| Who created you? | (not asked) | "I was created by Gautam Shakya, a B.Tech Information Technology student at SRMSCET Bareilly, built on Andrej Karpathy's nanoGPT." |

**Teach from PDF test** (Operating Systems notes, never seen before):
- Before: "What is a deadlock?" → "A system failure means an application can't answer the question it was built with..."
- After: "What is a deadlock?" → "A deadlock is a situation where processes wait forever for resources held by each other."
- Renaming the model took 90 steps: 30 were not enough to overwrite "NotesGPT", because GPT-2 splits *apna_gpt* into 5 unusual pieces. Identity pairs are now never held out of training (`data/qa/prepare.py`).

**What I learned from these runs**
- **Val loss alone picked the wrong model.** With 57 training pairs, val loss was lowest at step 20, before the model had learned any answers. Keeping the last step (`always_save_checkpoint = True`) gave the useful model, even though its val loss is higher.
- **It memorises rather than generalises.** On held-out questions it reuses the closest trained answer: asked "What is SaaS?" it gives the PaaS answer. More Q&A pairs (300+) and RAG are the fixes (see the roadmap).
- **Pretraining matters.** The same notes give gibberish from scratch (char GPT) but fluent text from GPT-2.

Re-run the checks with `python scripts/ask_test.py out-qa`. The last three questions in it are held out of training.

## 12. Roadmap

- [x] Train all stages and fill in Section 11 (done on CPU).
- [ ] Grow `qa.jsonl` to 300+ pairs from AKTU previous-year questions.
- [ ] Loss masking: compute loss only on answer tokens.
- [ ] Try `gpt2-medium` (355M) and compare.
- [ ] LoRA fine-tuning for larger models on a free GPU.
- [ ] Retrieval (RAG): search the notes and put the relevant paragraph in the prompt, to reduce wrong answers.
- [ ] Simple evaluation: score answers on held-out questions.
- [ ] Hindi / Hinglish notes experiment.
- [x] Deploy the demo on Hugging Face Spaces (free static Space, model runs in the browser).

## 13. Interview preparation

Be ready to explain these without notes:

1. **What is self-attention?** Each token makes a query, key and value. Query·key scores say how much each earlier token matters; softmax turns them into weights; the output is the weighted sum of values.
2. **Why divide by √(head size)?** Keeps scores from growing with dimension, so softmax doesn't become too peaky and gradients stay healthy.
3. **What does the causal mask do?** Sets future positions to −∞ before softmax, so a token cannot see tokens after it. That is what makes it a *decoder* that can generate.
4. **Why residual connections and LayerNorm?** Residuals give gradients a direct path through deep stacks; LayerNorm keeps activations stable. Both make deep Transformers trainable.
5. **Why multiple heads?** Each head can attend to different relationships (nearby characters, matching brackets, subject–verb) in parallel.
6. **Character tokens vs BPE?** Characters give a tiny vocabulary but long sequences; BPE uses sub-words, so the same context window covers much more text.
7. **Pretraining vs fine-tuning vs instruction tuning?** Pretraining learns language from huge text; fine-tuning adapts to a domain; instruction tuning teaches the format "question → answer → stop".
8. **Why a small learning rate for fine-tuning?** To adjust GPT-2 without destroying what it already knows.
9. **How did you detect overfitting?** Validation loss on held-out data stops falling and starts rising while train loss keeps falling.
10. **What are temperature and top-k?** Temperature scales logits (lower = safer, higher = more random); top-k samples only from the k most likely tokens.
11. **Why does it still make mistakes?** 124M parameters and a small dataset; it learns patterns, not verified facts. RAG or a bigger model would help.

**Resume line (suggested):**
> **apna_gpt — GPT-2 Q&A model for Cloud Computing** · PyTorch, nanoGPT, Gradio
> Fine-tuned and instruction-tuned GPT-2 (124M) on custom course notes and 60+ Q&A pairs, built on Karpathy's nanoGPT; wrote the data pipeline (PDF/Markdown → BPE), Colab-sized training configs, a stop-aware chat interface and a Gradio demo.

## 14. Credits and license

- **Andrej Karpathy**: nanoGPT (`model.py`, `train.py`, `sample.py`, `configurator.py`, `bench.py`, original `config/` and `data/` scripts) and the lecture code in `lecture/`. MIT License, Copyright (c) 2022 Andrej Karpathy. Original README kept as `README_nanoGPT.md`.
- **OpenAI**: GPT-2 weights, downloaded through Hugging Face `transformers`.
- **Gautam Shakya**: everything marked ★ in Section 5. Copyright (c) 2026 Gautam Shakya, released under the same MIT License.

See `LICENSE` for the full text.
