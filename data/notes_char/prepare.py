"""
Prepare your notes for a small character-level GPT trained from scratch
(the same idea as lecture/gpt.py, but run through nanoGPT's train.py).

Copyright (c) 2026 Gautam Shakya
Part of apna_gpt, built on nanoGPT by Andrej Karpathy (MIT License).

Reads the same files as data/notes/raw/ and runs:
    python data/notes_char/prepare.py
This writes train.bin, val.bin and meta.pkl (the character vocabulary).
"""
import os
import pickle
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'notes'))
from prepare import load_notes, clean, RAW_DIR  # reuse the notes loader

texts = [clean(t) for t in load_notes(RAW_DIR) if t.strip()]
if not texts:
    sys.exit(f"No notes found. Put .txt/.md/.pdf files in {RAW_DIR}")
data = '\n\n'.join(texts)
print(f"length of dataset in characters: {len(data):,}")

chars = sorted(set(data))
vocab_size = len(chars)
print(f"vocab size: {vocab_size}")
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

n = len(data)
train_ids = [stoi[c] for c in data[:int(n * 0.9)]]
val_ids = [stoi[c] for c in data[int(n * 0.9):]]
print(f"train has {len(train_ids):,} tokens | val has {len(val_ids):,} tokens")

np.array(train_ids, dtype=np.uint16).tofile(os.path.join(HERE, 'train.bin'))
np.array(val_ids, dtype=np.uint16).tofile(os.path.join(HERE, 'val.bin'))
with open(os.path.join(HERE, 'meta.pkl'), 'wb') as f:
    pickle.dump({'vocab_size': vocab_size, 'itos': itos, 'stoi': stoi}, f)
print("wrote train.bin, val.bin and meta.pkl")
