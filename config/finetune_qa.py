# Instruction-tune GPT-2 (124M) on question-answer pairs so it ANSWERS
# instead of just continuing text.
# Copyright (c) 2026 Gautam Shakya. Part of apna_gpt, built on nanoGPT (MIT).
#   python data/qa/prepare.py
#   python train.py config/finetune_qa.py
#   python chat.py --out_dir=out-qa

out_dir = 'out-qa'
dataset = 'qa'
init_from = 'gpt2'

eval_interval = 50
eval_iters = 20
log_interval = 5
always_save_checkpoint = True   # keep the LAST step: with ~60 pairs val loss bottoms out at
                                 # ~step 20, before the model has learned the answers (or its creator)
wandb_log = False

block_size = 128            # one Q&A pair is roughly 50-120 tokens
batch_size = 8
gradient_accumulation_steps = 4
max_iters = 100             # train loss ~0.10 by step 100; ~35 min on an 8-core CPU, minutes on a T4
dropout = 0.1

learning_rate = 5e-5
decay_lr = False

dtype = 'float16'
compile = False
