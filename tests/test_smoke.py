"""Every registered model builds and runs one forward pass on random input. No dataset is needed.

This checks that a model builds and returns logits of the right shape, not that it trains well.

    python tests/test_smoke.py                    # all models
    python tests/test_smoke.py resnet18 vit_tiny  # a subset
    pytest tests/
"""
import os
import sys
import time
import traceback

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from models import get_model_spec, list_models, resolve_input_size  # noqa: E402

NUM_CLASSES = 10
NATIVE_SIZE = 32  # CIFAR-sized input; models that need more are resized the way main.py does it


@torch.no_grad()
def run_one(name: str) -> int:
    spec = get_model_spec(name)
    img_size, _ = resolve_input_size(spec, None, NATIVE_SIZE)
    model = spec.build(num_classes=NUM_CLASSES, img_size=img_size).eval()
    out = model(torch.randn(2, 3, img_size, img_size))
    if isinstance(out, (tuple, list)):
        out = out[0]
    assert out.shape == (2, NUM_CLASSES), f"{spec.name}: output shape {tuple(out.shape)}"
    assert torch.isfinite(out).all(), f"{spec.name}: non-finite logits"
    return img_size


def test_all_models():
    failures = []
    for spec in list_models():
        try:
            run_one(spec.name)
        except Exception:
            failures.append(f"{spec.name}\n{traceback.format_exc()}")
    assert not failures, f"{len(failures)} model(s) failed:\n" + "\n".join(failures)


if __name__ == "__main__":
    names = sys.argv[1:] or [spec.name for spec in list_models()]
    failed = []
    start = time.time()
    for name in names:
        t0 = time.time()
        try:
            size = run_one(name)
            print(f"ok    {name:<28} {size:>4}px  {time.time() - t0:5.1f}s")
        except Exception:
            failed.append(name)
            print(f"FAIL  {name}")
            traceback.print_exc()
    print(f"\n{len(names) - len(failed)}/{len(names)} passed in {time.time() - start:.0f}s")
    sys.exit(1 if failed else 0)
