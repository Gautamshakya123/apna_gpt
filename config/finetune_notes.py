# Fine-tune GPT-2 (124M) on your own study notes.
# Copyright (c) 2026 Gautam Shakya. Part of apna_gpt, built on nanoGPT (MIT).
# Sized for a free Google Colab T4 GPU.
#   python data/notes/prepare.py
#   python train.py config/finetune_notes.py

out_dir = 'out-notes'
dataset = 'notes'
init_from = 'gpt2'          # 'gpt2-medium' also fits on a T4; 'gpt2-xl' does NOT

eval_interval = 25
eval_iters = 20
log_interval = 5
always_save_checkpoint = False   # only save when val loss improves
wandb_log = False

block_size = 128            # raise to 256-512 once you have lots of notes (also in data/notes/prepare.py)
batch_size = 8
gradient_accumulation_steps = 4
max_iters = 300             # small data overfits fast: watch val loss
dropout = 0.1

learning_rate = 3e-5        # small LR: we nudge GPT-2, we don't retrain it
decay_lr = False

dtype = 'float16'           # T4 has no bfloat16
compile = False             # torch.compile is slow to start on Colab
