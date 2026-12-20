"""
Upload apna_gpt to a free Hugging Face static Space (the model runs in the visitor's browser).

Copyright (c) 2026 Gautam Shakya
Part of apna_gpt, built on nanoGPT by Andrej Karpathy (MIT License).

    hf auth login                                     # once (pick "Log in with your browser")
    python scripts/export_onnx.py                     # out-pdf/ckpt.pt -> web/model/ (10 MB parts)
    python scripts/deploy_space.py <username>/apna_gpt

Why static: Hugging Face now needs a paid PRO plan to run Gradio (Python) Spaces, but static
Spaces (plain web pages) are free. So the Space gets web/index.html and the int8 ONNX model
(~125 MB); the browser downloads the model once and answers on the visitor's own device.
app.py (Gradio, with PDF training) is still the way to run apna_gpt on your own PC.
"""
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
WEB = os.path.join(ROOT, 'web')

README = """---
title: apna_gpt
emoji: 📘
colorFrom: indigo
colorTo: blue
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: GPT-2 by Gautam Shakya that answers questions from your PDF
---

# apna_gpt

A GPT-2 (124M) model fine-tuned and instruction-tuned by **Gautam Shakya** to answer
exam-style questions. Upload a PDF in the **Teach from PDF** tab and ask anything about it:
apna_gpt quotes the passage that best answers your question.

It runs entirely in your browser: the model (~125 MB, int8 ONNX) downloads once, and your
PDF never leaves your device.
Built on [nanoGPT](https://github.com/karpathy/nanoGPT) by Andrej Karpathy (MIT License).

It is a small model: answers can be wrong, so check them against your notes.
"""


def upload(repo_id):
    from huggingface_hub import HfApi
    model_dir = os.path.join(WEB, 'model')
    if not os.path.exists(os.path.join(model_dir, 'parts.json')):
        sys.exit("web/model/ not found: run python scripts/export_onnx.py first")
    api = HfApi()
    api.create_repo(repo_id, repo_type='space', space_sdk='static', exist_ok=True)
    have = set(api.list_repo_files(repo_id, repo_type='space'))
    # one small upload per model part, so a slow connection never times out; parts already there are
    # skipped, so running this again resumes. shortcut: skips by name only, re-export needs a new Space or deleting model/
    files = [(os.path.join(model_dir, n), f'model/{n}') for n in sorted(os.listdir(model_dir)) if n != 'parts.json']
    files += [(os.path.join(model_dir, 'parts.json'), 'model/parts.json'), (os.path.join(WEB, 'index.html'), 'index.html'),
              (os.path.join(ROOT, 'LICENSE'), 'LICENSE'), (README.encode('utf-8'), 'README.md')]
    for path, name in files:
        if name.startswith('model/part-') and name in have:
            continue
        api.upload_file(path_or_fileobj=path, path_in_repo=name, repo_id=repo_id, repo_type='space',
                        commit_message=f'Upload {name}')
        print('uploaded', name, flush=True)
    for old in ('style.css', 'model.onnx'):   # left over from the Space template / first upload try
        if old in have:
            api.delete_file(old, repo_id=repo_id, repo_type='space', commit_message=f'Remove {old}')
    print(f"live at https://huggingface.co/spaces/{repo_id}")


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    upload(sys.argv[1])
