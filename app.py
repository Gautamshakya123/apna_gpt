"""
Browser demo for apna_gpt (Gradio): ask questions, or teach it from a PDF.

Copyright (c) 2026 Gautam Shakya
Part of apna_gpt, built on nanoGPT by Andrej Karpathy (MIT License).

    pip install gradio pypdf
    python app.py                 # local only: http://127.0.0.1:7860 (uses out-pdf/ if it exists, else out-qa/)
    python app.py out-qa --share  # also prints a public *.gradio.live link (use on Colab)
    python app.py out-pdf         # start with the model you last trained from a PDF

"Teach from PDF" tab: upload a PDF -> "Read PDF":
  * pdf_search.py splits it into sentences; the Ask tab then finds the passage that best
    answers any question (why / how / what ...) and shows it above the model's own answer.
    Each browser session keeps its own PDF, so visitors on a public Space never see each other's.
  * on your own PC only: data/pdf/prepare.py also makes question-answer pairs from its
    definition sentences, and "Train" continues training the model on them (plus
    data/qa/qa.jsonl, so it keeps its old answers) -> saves to out-pdf/ and switches to it.
"""
import json
import os
import re
import subprocess
import sys

import gradio as gr
import torch

from chat import load_model, answer
from pdf_search import read_text, search, sentences

ROOT = os.path.dirname(os.path.abspath(__file__))
PDF_OUT = os.path.join(ROOT, 'out-pdf')
PDF_PAIRS = os.path.join(ROOT, 'data', 'pdf', 'qa_pdf.jsonl')
PDF_SOURCE = os.path.join(ROOT, 'data', 'pdf', 'source.txt')   # last PDF read on this PC

args = [a for a in sys.argv[1:] if not a.startswith('--')]
ON_SPACE = bool(os.environ.get('SPACE_ID'))  # set by Hugging Face Spaces: no training there (slow CPU, files reset)
default_dir = PDF_OUT if os.path.exists(os.path.join(PDF_OUT, 'ckpt.pt')) else os.path.join(ROOT, 'out-qa')
state = {'out_dir': args[0] if args else default_dir}
state['model'], device = load_model(state['out_dir'])


def respond(question, temperature, max_new_tokens, pdf_sents):
    if not question.strip():
        return "Type a question first."
    reply = answer(state['model'], question, device, int(max_new_tokens), float(temperature))
    # questions about apna_gpt itself ("Who are you?") are answered by the model, not the PDF
    passage = None if re.search(r'\byou(r|rself)?\b', question, re.I) else search(pdf_sents, question)
    if passage and reply.strip() in passage:   # the model already learned this passage
        return f"From your PDF:\n{passage}"
    if passage:
        return f"From your PDF:\n{passage}\n\napna_gpt's own answer:\n{reply}"
    return reply


def read_pdf(pdf_path, pdf_sents):
    """Load a PDF for answering; on your own PC also make training questions from it."""
    if not pdf_path:
        return pdf_sents, "Upload a PDF first."
    sents = sentences(read_text(pdf_path))
    if not sents:
        return pdf_sents, "No text found. Scanned PDFs (images) have no text; use a typed PDF."
    msg = f"Read {len(sents)} sentences. The Ask tab now answers from this PDF."
    if not ON_SPACE:
        with open(PDF_SOURCE, 'w', encoding='utf-8') as f:
            f.write('\n'.join(sents))
        msg += "\n\nTo also train the model on it, press Train below.\n\n" + make_pairs(pdf_path)
    return sents, msg


def make_pairs(pdf_path):
    if not pdf_path:
        return "Upload a PDF first."
    run = subprocess.run([sys.executable, os.path.join('data', 'pdf', 'prepare.py'), pdf_path],
                         cwd=ROOT, capture_output=True, text=True)
    if run.returncode != 0:
        return (run.stdout + run.stderr).strip()
    with open(PDF_PAIRS, encoding='utf-8') as f:
        pairs = [json.loads(line) for line in f if line.strip()]
    preview = '\n\n'.join(f"Q: {p['question']}\nA: {p['answer']}" for p in pairs[:10])
    more = f"\n\n... and {len(pairs) - 10} more in data/pdf/qa_pdf.jsonl" if len(pairs) > 10 else ''
    return run.stdout.strip() + "\n\nFirst pairs:\n\n" + preview + more


def train_on_pdf(steps):
    """Continue training the current model on data/pdf, streaming the log, then switch to it."""
    if not os.path.exists(os.path.join(ROOT, 'data', 'pdf', 'train.bin')):
        yield "Make questions from a PDF first."
        return
    steps = int(steps)
    yield "Copying the current model to out-pdf/ ..."
    # train.py's resume keeps the step count; reset it so training runs exactly `steps` steps
    # and saves at the end (it saves only at steps that are multiples of eval_interval)
    ckpt = torch.load(os.path.join(state['out_dir'], 'ckpt.pt'), map_location='cpu', weights_only=False)
    ckpt['iter_num'], ckpt['best_val_loss'] = 0, 1e9
    os.makedirs(PDF_OUT, exist_ok=True)
    torch.save(ckpt, os.path.join(PDF_OUT, 'ckpt.pt'))
    del ckpt
    cmd = [sys.executable, '-u', 'train.py', 'config/finetune_qa.py', '--dataset=pdf',
           f'--out_dir={PDF_OUT}', '--init_from=resume', f'--max_iters={steps}',
           f'--eval_interval={steps}', '--eval_iters=10']
    if device == 'cpu':
        cmd += ['--device=cpu', '--dtype=float32']
    log = f"Training for {steps} steps (about {steps * 20 // 60 + 1} min on a CPU, much less on a GPU)...\n"
    yield log
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1)
    for line in proc.stdout:
        if line.startswith(('iter', 'step', 'saving')):
            log += line
            yield log
    if proc.wait() != 0:
        yield log + "\nTraining failed. Run the same command in a terminal to see the error:\n" + ' '.join(cmd)
        return
    state['model'], _ = load_model(PDF_OUT, device=device)
    state['out_dir'] = PDF_OUT
    yield (log + "\nDone. The Ask tab now uses the PDF-trained model (out-pdf/).\n"
                 "Next time start it with: python app.py out-pdf")


saved = [] if ON_SPACE or not os.path.exists(PDF_SOURCE) else open(PDF_SOURCE, encoding='utf-8').read().split('\n')

with gr.Blocks(title="apna_gpt") as demo:
    pdf_sents = gr.State(saved)
    with gr.Tab("Ask"):
        with gr.Row():
            with gr.Column():
                question = gr.Textbox(label="Question", placeholder="Ask anything about your PDF, e.g. Why does thrashing happen?")
                temperature = gr.Slider(0.1, 1.5, value=0.7, step=0.1, label="Temperature (lower = more careful)")
                max_new = gr.Slider(20, 300, value=150, step=10, label="Max new tokens")
                ask = gr.Button("Submit", variant="primary")
            reply = gr.Textbox(label="apna_gpt answer", lines=8)
        gr.Examples([["What is your name?"], ["What is a deadlock?"], ["Explain MapReduce."]], inputs=[question])
        ask.click(respond, [question, temperature, max_new, pdf_sents], reply)
        question.submit(respond, [question, temperature, max_new, pdf_sents], reply)

    with gr.Tab("Teach from PDF"):
        gr.Markdown("1. Upload a typed PDF (scanned pages have no text). "
                    "2. **Read PDF**: the Ask tab then answers any question from it, quoting the best-matching passage."
                    + ("" if ON_SPACE else " 3. **Train** (optional): the model itself learns the PDF's "
                       "definitions (*\"X is ...\"*), so it can answer them without the PDF."))
        pdf = gr.File(label="PDF notes", file_types=[".pdf", ".txt", ".md"], type="filepath")
        read = gr.Button("Read PDF")
        read_out = gr.Textbox(label="Result", lines=12)
        read.click(read_pdf, [pdf, pdf_sents], [pdf_sents, read_out])
        with gr.Column(visible=not ON_SPACE):   # no training on Spaces: slow CPU, files reset
            steps = gr.Slider(10, 200, value=50, step=10, label="Training steps (more = learns better, takes longer)")
            train = gr.Button("Train on these questions", variant="primary")
            train_log = gr.Textbox(label="Training log", lines=12)
            train.click(train_on_pdf, steps, train_log)

if __name__ == '__main__':
    demo.launch(share='--share' in sys.argv)  # public link only when asked
