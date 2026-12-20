"""
Prepare question-answer pairs for instruction tuning GPT-2.

Copyright (c) 2026 Gautam Shakya
Part of apna_gpt, built on nanoGPT by Andrej Karpathy (MIT License).

Each line of data/qa/qa.jsonl is {"question": "...", "answer": "..."}.
Every pair is written in one fixed template and ends with <|endoftext|>,
so the model learns (1) to answer after "### Answer:" and (2) to stop.

    python data/qa/prepare.py
"""
import json
import os
import random
import sys
import numpy as np
import tiktoken

HERE = os.path.dirname(os.path.abspath(__file__))
QA_FILE = os.path.join(HERE, 'qa.jsonl')
MIN_VAL_TOKENS = 256  # 2 x block_size in config/finetune_qa.py

PROMPT_TEMPLATE = "### Question:\n{question}\n\n### Answer:\n"


def format_pair(question, answer):
    return PROMPT_TEMPLATE.format(question=question.strip()) + answer.strip()


def main(qa_files=(QA_FILE,), out_dir=HERE):
    """Write train.bin/val.bin in out_dir from one or more .jsonl files (data/pdf reuses this)."""
    pairs = []
    for qa_file in qa_files:
        with open(qa_file, 'r', encoding='utf-8') as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if not row.get('question') or not row.get('answer'):
                    sys.exit(f"{qa_file} line {line_no}: needs both 'question' and 'answer'")
                pairs.append(format_pair(row['question'], row['answer']))
    print(f"loaded {len(pairs)} question-answer pairs")

    # hold out whole pairs for validation, so val questions are unseen
    # identity pairs ("Who are you?") must be learned, so they are never held out
    must_train = [p for p in pairs if 'apna_gpt' in p]
    pairs = [p for p in pairs if 'apna_gpt' not in p]
    random.Random(1337).shuffle(pairs)
    n_val = max(3, len(pairs) // 10)
    val_pairs, train_pairs = pairs[:n_val], pairs[n_val:] + must_train

    enc = tiktoken.get_encoding('gpt2')

    def encode(examples):
        ids = []
        for ex in examples:
            ids.extend(enc.encode_ordinary(ex))
            ids.append(enc.eot_token)
        return ids

    train_ids, val_ids = encode(train_pairs), encode(val_pairs)
    print(f"train {len(train_pairs)} pairs / {len(train_ids):,} tokens | "
          f"val {len(val_pairs)} pairs / {len(val_ids):,} tokens")
    if len(val_ids) < MIN_VAL_TOKENS:
        print(f"WARNING: val set has only {len(val_ids)} tokens. Add more pairs, "
              f"or lower block_size in config/finetune_qa.py below {len(val_ids)}.")

    np.array(train_ids, dtype=np.uint16).tofile(os.path.join(out_dir, 'train.bin'))
    np.array(val_ids, dtype=np.uint16).tofile(os.path.join(out_dir, 'val.bin'))
    print("wrote train.bin and val.bin")


if __name__ == '__main__':
    main()
