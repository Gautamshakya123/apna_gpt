"""
Ask a trained apna_gpt checkpoint a fixed set of test questions.

Copyright (c) 2026 Gautam Shakya
Part of apna_gpt, built on nanoGPT by Andrej Karpathy (MIT License).

    python scripts/ask_test.py out-qa
The last three questions are held out of training (see data/qa/prepare.py).
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import torch
from chat import load_model, answer

out_dir = sys.argv[1] if len(sys.argv) > 1 else 'out-qa'
ck = torch.load(os.path.join(out_dir, 'ckpt.pt'), map_location='cpu', weights_only=False)
print('checkpoint iter', ck['iter_num'], '| best val loss', round(float(ck['best_val_loss']), 4))
del ck
model, device = load_model(out_dir)
qs = ["Who created you?", "What is your name?", "What is PaaS?", "Explain MapReduce.",
      "What is SaaS?", "What is a hypervisor?", "What is load balancing?"]
for q in qs:
    torch.manual_seed(1337)
    print(f"\nQ: {q}\nA: {answer(model, q, device, temperature=0.7)}")
