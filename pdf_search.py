"""
Read a PDF and find the passage that best answers a question (keyword search, no training).

Copyright (c) 2026 Gautam Shakya
Part of apna_gpt, built on nanoGPT by Andrej Karpathy (MIT License).

Used by app.py (Ask tab answers from the shared PDF) and data/pdf/prepare.py (sentences).
    python pdf_search.py --test
"""
import math
import re
from collections import Counter

HEADING = '\u00b6'   # marks heading lines inside the text
STOP = set("""a an the is are was were be been being am do does did of in on at to for from by with
and or but not no as it its this that these those there here what which who whom whose why how when
where can could should would will shall may might must about into than then so such i me my you your
we our they them their he she his her explain describe define tell give list name mean means""".split())


def read_text(path):
    if path.lower().endswith('.pdf'):
        from pypdf import PdfReader
        return '\n'.join((page.extract_text() or '') for page in PdfReader(path).pages)
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        return f.read()


def sentences(text):
    # a short line with no end punctuation is a heading: mark it with HEADING so it is
    # never joined to a sentence, used as a question, or added to an answer
    text = re.sub(r'(?m)^\s*(?:#+\s*)?([A-Z][^\n.!?;]{0,80}?)[ \t]*$',
                  lambda m: f'{HEADING}{m.group(1)}.' if len(m.group(1).split()) <= 10 else m.group(0), text)
    text = re.sub(r'(?m)^\s*(#+|[-*•]|\d+[.)])\s+', '', text)   # bullets, numbering
    text = re.sub(r'[*_`]', '', text)                             # markdown emphasis
    text = re.sub(r'\s+', ' ', text).strip()                      # PDFs break lines mid-sentence
    return [s.strip() for s in re.split(rf'(?<=[.!?])\s+(?=[A-Z{HEADING}])', text) if s.strip()]


def _words(text):
    # crude stemming ("processes" -> "process") so plural and singular match
    return [re.sub(r'(es|s)$', '', w) if len(w) > 4 else w
            for w in re.findall(r'[a-z0-9]+', text.lower()) if w not in STOP and len(w) > 1]


def search(sents, question, min_coverage=0.5):
    """Best passage (a sentence plus the next one) for the question, or None if nothing matches well."""
    q = set(_words(question))
    if not q or not sents:
        return None
    docs = [set(_words(s)) for s in sents]
    df = Counter(w for d in docs for w in d)
    known = {w for w in q if df[w]}
    if len(known) * 2 < len(q):        # most of the question's words are not in the PDF at all
        return None
    idf = {w: math.log((len(docs) + 1) / (df[w] + 0.5)) for w in known}   # rare words count more
    total = sum(idf.values())
    best_i, best = None, 0.0
    for i, d in enumerate(docs):
        if sents[i].startswith(HEADING):
            continue
        score = sum(idf[w] for w in known & d)
        if score > best:
            best_i, best = i, score
    if best_i is None or best < min_coverage * total:
        return None
    passage = sents[best_i]
    nxt = sents[best_i + 1] if best_i + 1 < len(sents) else ''
    # add the next sentence only if it continues the same point
    if nxt and not nxt.startswith(HEADING) and (
            re.match(r'(It|Its|This|These|They|Such|So|Therefore|However)\b', nxt) or known & set(_words(nxt))):
        passage += ' ' + nxt
    return passage


def _self_test():
    text = ("Memory Management\nPaging divides memory into fixed-size pages. Frames hold pages in RAM.\n"
            "Deadlocks\nProcesses wait forever when each holds a resource the other needs. "
            "This is called a deadlock.\nScheduling\nRound robin gives each process a time slice.")
    s = sentences(text)
    assert search(s, "Why do processes wait forever?").startswith("Processes wait forever"), search(s, "Why do processes wait forever?")
    assert search(s, "How does round robin work?").startswith("Round robin"), s
    assert search(s, "What is the capital of France?") is None
    assert search(s, "Why does a deadlock happen?").endswith("called a deadlock."), search(s, "Why does a deadlock happen?")
    assert search(s, "What is paging?") == "Paging divides memory into fixed-size pages."
    print("self-test passed")


if __name__ == '__main__':
    _self_test()
