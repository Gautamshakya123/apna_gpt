"""
Turn a PDF (or .txt / .md) into question-answer pairs, then into a training set.

Copyright (c) 2026 Gautam Shakya
Part of apna_gpt, built on nanoGPT by Andrej Karpathy (MIT License).

    python data/pdf/prepare.py path/to/notes.pdf
    python data/pdf/prepare.py --test          # self-check of the pair maker

It looks for definition sentences ("A hypervisor is ...", "IaaS refers to ...")
and makes "What is a hypervisor?" -> that sentence (plus the next one if short).
Writes:
    data/pdf/qa_pdf.jsonl     the generated pairs (open it to check or edit them)
    data/pdf/train.bin/val.bin  generated pairs + data/qa/qa.jsonl, so the model
                                keeps its old answers while learning the new ones
Train on it:  python train.py config/finetune_qa.py --dataset=pdf ...  (app.py does this for you)
"""
import importlib.util
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_JSONL = os.path.join(HERE, 'qa_pdf.jsonl')
MAX_PAIRS = 300
MAX_ANSWER_WORDS = 60   # keeps question + answer inside block_size = 128 tokens


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


search_mod = _load('pdf_search', os.path.join(HERE, '..', '..', 'pdf_search.py'))
read_text, sentences, HEADING = search_mod.read_text, search_mod.sentences, search_mod.HEADING
qa_prep = _load('qa_prepare', os.path.join(HERE, '..', 'qa', 'prepare.py'))

# "<article> <term of 1-5 words> is/are/means/refers to <rest>"
DEFINITION = re.compile(
    r"^(?:(A|An|The)\s+)?([A-Za-z][\w()/+.\-]*(?:\s+[\w()/+.\-]+){0,4}?)\s+"
    r"(is|are|means|refers to)\s+(.{15,})$")
NOT_A_TERM = {'it', 'this', 'that', 'there', 'these', 'those', 'they', 'he', 'she', 'we',
              'which', 'what', 'each', 'one', 'here', 'its', 'such', 'all', 'both', 'so', 'i',
              'example', 'examples', 'common', 'classic', 'main', 'key', 'other', 'another',
              'following', 'first', 'second', 'next', 'last', 'result', 'goal', 'idea', 'reason'}


def make_pairs(text):
    sents = sentences(text)
    pairs, seen = [], set()
    for i, s in enumerate(sents):
        m = DEFINITION.match(s)
        if not m:
            continue
        article, term, verb, _ = m.groups()
        words = term.split()
        if words[0].lower() in NOT_A_TERM or len(s.split()) < 6:
            continue
        if article == 'The' and len(words) == 1 and words[0].islower():
            continue                                 # "The provider is ..." is a role, not a term
        if len(words) > 1 and words[0][1:].islower() and all(w.islower() for w in words[1:]):
            term = term[0].lower() + term[1:]        # "Cloud computing" -> "cloud computing"; keep "Apache Hadoop"
        art = (article.lower() + ' ') if article else ''
        question = f"What {'are' if verb == 'are' else 'is'} {art}{term}?"
        if question.lower() in seen:
            continue
        answer = s
        if (i + 1 < len(sents) and not sents[i + 1].startswith(HEADING)
                and not DEFINITION.match(sents[i + 1])     # next one is its own pair
                and len((s + ' ' + sents[i + 1]).split()) <= MAX_ANSWER_WORDS):
            answer = s + ' ' + sents[i + 1]
        words = answer.split()
        if len(words) > MAX_ANSWER_WORDS:
            answer = ' '.join(words[:MAX_ANSWER_WORDS]).rstrip(',;:') + '.'
        seen.add(question.lower())
        pairs.append({'question': question, 'answer': answer})
        if len(pairs) >= MAX_PAIRS:
            break
    return pairs


def main(path):
    text = read_text(path)
    if not text.strip():
        sys.exit(f"No text found in {path}. Scanned PDFs (images) have no text; use a typed PDF.")
    pairs = make_pairs(text)
    print(f"read {len(text):,} characters | made {len(pairs)} question-answer pairs")
    if not pairs:
        sys.exit("No definition sentences found (like 'X is ...'). Add pairs to data/qa/qa.jsonl by hand instead.")
    with open(OUT_JSONL, 'w', encoding='utf-8') as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + '\n')
    print(f"wrote {os.path.relpath(OUT_JSONL)}")
    qa_prep.main((qa_prep.QA_FILE, OUT_JSONL), HERE)


def _self_test():
    text = ("# Virtualization\nA hypervisor is software that creates and runs virtual machines. "
            "It shares one server between many guests.\n- IaaS refers to renting servers, storage "
            "and networks over the internet.\nIt is very useful in practice. Containers are light "
            "packages of an application and its libraries. They start in seconds. Examples are Docker and Podman. "
            "The provider is responsible for the hardware.\nUnit 3: Cloud Architecture\n"
            "Cloud architecture is often described in layers, from hardware up to applications.")
    pairs = make_pairs(text)
    qs = [p['question'] for p in pairs]
    assert qs == ["What is a hypervisor?", "What is IaaS?", "What are Containers?",
                  "What is cloud architecture?"], qs
    assert 'Unit 3' not in pairs[2]['answer'], pairs[2]
    assert pairs[1]['answer'].endswith('internet.'), pairs[1]   # not joined to 'Containers are ...'
    assert pairs[0]['answer'].endswith("many guests."), pairs[0]
    print("self-test passed:", qs)


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    _self_test() if sys.argv[1] == '--test' else main(sys.argv[1])
