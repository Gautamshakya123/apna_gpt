"""
Prepare your own study notes for fine-tuning GPT-2 (BPE tokens).

Copyright (c) 2026 Gautam Shakya
Part of apna_gpt, built on nanoGPT by Andrej Karpathy (MIT License).

Put .txt, .md or .pdf files in data/notes/raw/ and run:
    python data/notes/prepare.py
This writes data/notes/train.bin and data/notes/val.bin.
"""
import os
import re
import sys
import numpy as np
import tiktoken

HERE = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(HERE, 'raw')
BLOCK_SIZE = 128      # keep equal to block_size in config/finetune_notes.py
MIN_VAL_TOKENS = 2 * BLOCK_SIZE


def read_pdf(path):
    try:
        from pypdf import PdfReader
    except ImportError:
        print(f"skipping {path}: run `pip install pypdf` to read PDF files")
        return ''
    reader = PdfReader(path)
    return '\n'.join((page.extract_text() or '') for page in reader.pages)


def load_notes(raw_dir):
    texts = []
    for root, _, files in os.walk(raw_dir):
        for name in sorted(files):
            path = os.path.join(root, name)
            ext = os.path.splitext(name)[1].lower()
            if ext in ('.txt', '.md'):
                with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                    text = f.read()
            elif ext == '.pdf':
                text = read_pdf(path)
            else:
                continue
            print(f"loaded {os.path.relpath(path, HERE)} ({len(text):,} chars)")
            texts.append(text)
    return texts


def clean(text):
    text = text.replace('\r\n', '\n').replace('\t', ' ')
    text = re.sub(r'[ \u00a0]+', ' ', text)      # collapse repeated spaces
    text = re.sub(r'\n{3,}', '\n\n', text)        # at most one blank line
    return text.strip()


def main():
    texts = [clean(t) for t in load_notes(RAW_DIR) if t.strip()]
    if not texts:
        sys.exit(f"No notes found. Put .txt/.md/.pdf files in {RAW_DIR}")

    enc = tiktoken.get_encoding('gpt2')
    # each document ends with <|endoftext|> so the model learns document boundaries
    ids = []
    for t in texts:
        ids.extend(enc.encode_ordinary(t))
        ids.append(enc.eot_token)

    n = len(ids)
    # normally 10% for validation, but never less than MIN_VAL_TOKENS
    # (train.py crashes if a split is shorter than block_size)
    n_val = min(max(int(n * 0.1), MIN_VAL_TOKENS), n // 3)
    split = n - n_val
    train_ids, val_ids = ids[:split], ids[split:]
    print(f"total {n:,} tokens | train {len(train_ids):,} | val {len(val_ids):,}")
    if len(val_ids) < MIN_VAL_TOKENS:
        print(f"WARNING: only {n} tokens of notes. Add more notes, "
              f"or lower block_size in config/finetune_notes.py below {len(val_ids)}.")

    np.array(train_ids, dtype=np.uint16).tofile(os.path.join(HERE, 'train.bin'))
    np.array(val_ids, dtype=np.uint16).tofile(os.path.join(HERE, 'val.bin'))
    print("wrote train.bin and val.bin")


if __name__ == '__main__':
    main()
