"""
Export the trained apna_gpt checkpoint to ONNX so it runs inside a web browser (web/index.html).

Copyright (c) 2026 Gautam Shakya
Part of apna_gpt, built on nanoGPT by Andrej Karpathy (MIT License).

    python scripts/export_onnx.py            # out-pdf/ckpt.pt -> web/model/ (int8 ONNX, ~125 MB in 10 MB parts)
    python scripts/export_onnx.py out-qa     # another checkpoint

Needs: pip install onnx onnxscript onnxruntime
The browser model takes token ids (1, T) and returns the logits of the last position (1, vocab).
It is exported without a KV cache: each new token re-reads the whole prompt, which is fine
for short answers. shortcut: no KV cache, add one if answers longer than ~150 tokens are needed.
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chat import load_model, enc, PROMPT_TEMPLATE  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB = os.path.join(ROOT, 'web')


class LastLogits(torch.nn.Module):
    def __init__(self, gpt):
        super().__init__()
        self.gpt = gpt

    def forward(self, input_ids):
        logits, _ = self.gpt(input_ids)   # nanoGPT returns only the last position when no targets
        return logits[:, -1, :]


def main(out_dir='out-pdf'):
    from onnxruntime.quantization import quantize_dynamic, QuantType
    import onnxruntime as ort

    model, _ = load_model(os.path.join(ROOT, out_dir), device='cpu')
    wrapped = LastLogits(model.float()).eval()
    os.makedirs(WEB, exist_ok=True)
    fp32 = os.path.join(WEB, 'model_fp32.onnx')
    final = os.path.join(WEB, 'model.onnx')

    ids = torch.tensor([enc.encode_ordinary(PROMPT_TEMPLATE.format(question='What is a deadlock?'))])
    torch.onnx.export(wrapped, (ids,), fp32, input_names=['input_ids'], output_names=['logits'],
                      dynamic_shapes={'input_ids': {1: torch.export.Dim('seq', min=1, max=1024)}},
                      dynamo=True, external_data=False)
    quantize_dynamic(fp32, final, weight_type=QuantType.QInt8)
    os.remove(fp32)

    # check: the int8 browser model picks the same next tokens as PyTorch
    with torch.no_grad():
        want = wrapped(ids).numpy()
    got = ort.InferenceSession(final).run(None, {'input_ids': ids.numpy()})[0]
    top_want, top_got = np.argsort(-want[0])[:5], np.argsort(-got[0])[:5]
    assert top_want[0] == top_got[0], (top_want, top_got)
    print(f"top-5 next tokens torch {top_want.tolist()} vs onnx {top_got.tolist()}")
    split(final)


def split(path, part_mb=10):
    """Cut the model into 10 MB parts: big single uploads time out on slow connections.
    web/index.html downloads web/model/parts.json, then the parts, and joins them."""
    import json
    import shutil
    out = os.path.join(WEB, 'model')
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    with open(path, 'rb') as f:
        data = f.read()
    names = []
    for i in range(0, len(data), part_mb * 1_000_000):
        names.append(f'part-{len(names):02d}.bin')
        with open(os.path.join(out, names[-1]), 'wb') as f:
            f.write(data[i:i + part_mb * 1_000_000])
    with open(os.path.join(out, 'parts.json'), 'w') as f:
        json.dump({'size': len(data), 'parts': names}, f)
    os.remove(path)
    print(f"wrote web/model/ ({len(data) / 1e6:.0f} MB in {len(names)} parts)")


if __name__ == '__main__':
    main(*sys.argv[1:])
