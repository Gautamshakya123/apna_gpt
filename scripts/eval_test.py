"""
Score a model on the held-out test set in data/eval/test.jsonl.

Copyright (c) 2026 Gautam Shakya
Part of apna_gpt, built on nanoGPT by Andrej Karpathy (MIT License).

    python scripts/eval_test.py out-pdf     # a fine-tuned checkpoint folder
    python scripts/eval_test.py gpt2        # base GPT-2, for comparison
    python scripts/eval_test.py --test      # self-test of the scoring rule

Rubric, per question, from the share of its key terms found in the answer:
2 = at least 60% (correct, main points), 1 = at least 25% (on topic, partial), 0 = less.
Answers are saved to logs/eval_<model>.jsonl, so scores can be checked by hand.
"""
import json
import os
import re
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
TEST_FILE = os.path.join(ROOT, 'data', 'eval', 'test.jsonl')
QA_FILE = os.path.join(ROOT, 'data', 'qa', 'qa.jsonl')


def load_jsonl(path, keys):
    rows = []
    with open(path, 'r', encoding='utf-8') as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not all(row.get(k) for k in keys):
                sys.exit(f"{path} line {line_no}: needs {', '.join(keys)}")
            rows.append(row)
    return rows


def norm(question):
    return ' '.join(re.findall(r'[a-z0-9]+', question.lower()))


def score(text, keywords):
    """Return (0, 1 or 2, key terms found) for one answer."""
    hits = [k for k in keywords if k in text.lower()]
    share = len(hits) / len(keywords)
    return (2 if share >= 0.6 else 1 if share >= 0.25 else 0), hits


def main(name):
    tests = load_jsonl(TEST_FILE, ('question', 'reference', 'keywords'))
    train = {norm(r['question']) for r in load_jsonl(QA_FILE, ('question', 'answer'))}
    leaked = [t['question'] for t in tests if norm(t['question']) in train]
    if leaked:
        sys.exit(f"test questions also in {QA_FILE}, so the test is not fair: {leaked}")

    import torch
    from chat import load_model, answer
    model, device = load_model(name, name if name.startswith('gpt2') else 'resume')
    results = []
    for t in tests:
        torch.manual_seed(1337)  # same randomness for every model
        text = answer(model, t['question'], device, temperature=0.7)
        s, hits = score(text, t['keywords'])
        results.append(dict(unit=t['unit'], question=t['question'], answer=text, score=s, hits=hits))
        print(f"[{s}] {t['question']}")

    mean = sum(r['score'] for r in results) / len(results)
    on_topic = sum(r['score'] >= 1 for r in results) / len(results)
    print(f"\n{name}: mean score {mean:.2f} / 2 | on topic {on_topic:.0%} | {len(results)} questions")
    log = os.path.join(ROOT, 'logs', f"eval_{os.path.basename(os.path.normpath(name))}.jsonl")
    with open(log, 'w', encoding='utf-8') as f:
        for r in results:
            f.write(json.dumps(r) + '\n')
    print(f"answers saved to {log}")


def _self_test():
    kw = ['nova', 'swift', 'cinder', 'neutron']
    assert score('Nova, Swift and Cinder', kw)[0] == 2      # 75%
    assert score('it uses swift', kw)[0] == 1               # 25%
    assert score('a cloud platform', kw)[0] == 0
    assert score('', kw)[0] == 0
    assert score('NOVA and SWIFT', kw)[1] == ['nova', 'swift']
    assert norm('What is PaaS?') == norm('what is  paas')
    for t in load_jsonl(TEST_FILE, ('question', 'reference', 'keywords')):  # catches key-term typos
        assert score(t['reference'], t['keywords'])[0] == 2, f"reference misses its key terms: {t['question']}"
    from chat import PROMPT_TEMPLATE as chat_template
    from data.qa.prepare import PROMPT_TEMPLATE as train_template
    assert chat_template == train_template, "chat.py and data/qa/prepare.py prompt templates differ"
    print('self-test passed')


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    _self_test() if sys.argv[1] == '--test' else main(sys.argv[1])
