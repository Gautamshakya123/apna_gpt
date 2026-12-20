"""
Ask your instruction-tuned apna_gpt questions in the terminal.

Copyright (c) 2026 Gautam Shakya
Part of apna_gpt, built on nanoGPT by Andrej Karpathy (MIT License).

    python chat.py --out_dir=out-qa                  # interactive
    python chat.py --out_dir=out-qa --question="What is PaaS?"
    python chat.py --init_from=gpt2 --question="What is PaaS?"   # base GPT-2, for comparison
"""
import os
from contextlib import nullcontext

import tiktoken
import torch
from torch.nn import functional as F

from model import GPTConfig, GPT

PROMPT_TEMPLATE = "### Question:\n{question}\n\n### Answer:\n"  # same as data/qa/prepare.py
enc = tiktoken.get_encoding('gpt2')


def pick_device():
    if torch.cuda.is_available():
        return 'cuda'
    if getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def load_model(out_dir='out-qa', init_from='resume', device=None):
    """Load a fine-tuned checkpoint from out_dir, or plain GPT-2 if init_from='gpt2'."""
    device = device or pick_device()
    if init_from == 'resume':
        ckpt_path = os.path.join(out_dir, 'ckpt.pt')
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"{ckpt_path} not found. Train first: python train.py config/finetune_qa.py")
        checkpoint = torch.load(ckpt_path, map_location=device)
        model = GPT(GPTConfig(**checkpoint['model_args']))
        state_dict = checkpoint['model']
        prefix = '_orig_mod.'  # added by torch.compile
        for k in list(state_dict):
            if k.startswith(prefix):
                state_dict[k[len(prefix):]] = state_dict.pop(k)
        model.load_state_dict(state_dict)
    else:
        model = GPT.from_pretrained(init_from, dict(dropout=0.0))
    model.eval().to(device)
    return model, device


@torch.no_grad()
def answer(model, question, device, max_new_tokens=150, temperature=0.7, top_k=50):
    """Generate an answer and stop at <|endoftext|> (which the Q&A data taught it to emit)."""
    prompt = PROMPT_TEMPLATE.format(question=question.strip())
    idx = torch.tensor([enc.encode_ordinary(prompt)], dtype=torch.long, device=device)
    ctx = torch.amp.autocast(device_type='cuda', dtype=torch.float16) if device == 'cuda' else nullcontext()
    new_tokens = []
    with ctx:
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -model.config.block_size:]
            logits, _ = model(idx_cond)
            logits = logits[:, -1, :].float() / temperature
            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('inf')
            next_id = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            if next_id.item() == enc.eot_token:
                break
            new_tokens.append(next_id.item())
            idx = torch.cat((idx, next_id), dim=1)
    text = enc.decode(new_tokens)
    return text.split('### Question:')[0].strip()  # safety net if it starts a new question


if __name__ == '__main__':
    # defaults, overridable with --key=value (nanoGPT's configurator)
    out_dir = 'out-qa'
    init_from = 'resume'
    question = ''
    max_new_tokens = 150
    temperature = 0.7
    top_k = 50
    seed = 1337
    exec(open('configurator.py').read())

    torch.manual_seed(seed)
    model, device = load_model(out_dir, init_from)
    print(f"apna_gpt by Gautam Shakya | model: {init_from if init_from != 'resume' else out_dir} | device: {device}")

    if question:
        print(answer(model, question, device, max_new_tokens, temperature, top_k))
    else:
        print("Ask a question (empty line to quit).")
        while True:
            q = input("\nYou: ").strip()
            if not q:
                break
            print("apna_gpt:", answer(model, q, device, max_new_tokens, temperature, top_k))
