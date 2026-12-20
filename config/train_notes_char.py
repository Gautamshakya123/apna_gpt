# Train a tiny character-level GPT FROM SCRATCH on your notes.
# This is the lecture/gpt.py model, run through nanoGPT's train.py.
# Copyright (c) 2026 Gautam Shakya. Part of apna_gpt, built on nanoGPT (MIT).
#   python data/notes_char/prepare.py
#   python train.py config/train_notes_char.py
#   python sample.py --out_dir=out-notes-char --start="Cloud computing"

out_dir = 'out-notes-char'
dataset = 'notes_char'
init_from = 'scratch'

eval_interval = 250
eval_iters = 50
log_interval = 50
always_save_checkpoint = False
wandb_log = False

block_size = 128
batch_size = 32
gradient_accumulation_steps = 1

n_layer = 4
n_head = 4
n_embd = 256
dropout = 0.2

learning_rate = 1e-3
max_iters = 2000
lr_decay_iters = 2000
min_lr = 1e-4
beta2 = 0.99
warmup_iters = 100
compile = False             # torch.compile needs a C++ compiler (missing on Windows/Colab by default)

# on a laptop without a GPU add:  --device=cpu --compile=False --dtype=float32
