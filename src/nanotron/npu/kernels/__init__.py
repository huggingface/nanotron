"""NPU kernel implementations (plan §1.1 ``npu/kernels/``).

Design rules
------------
* **No eager submodule import**: this package must stay importable (and torch-free)
  until a kernel module is imported explicitly, so ``import nanotron`` keeps its
  "no accelerator runtime on a CUDA/CPU process" property (D1 ①).
* Each kernel module owns one flash-attn symbol family and is exposed to shared code
  by the ``sys.modules`` shadow shims of W10 -- nothing here patches anything.
"""

__all__: list = []
