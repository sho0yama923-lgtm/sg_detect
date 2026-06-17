import os
import sys

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

print("Python:", sys.version)

try:
    import cellpose  # noqa: F401

    try:
        from importlib.metadata import version

        print("cellpose version:", version("cellpose"))
    except Exception:
        print("cellpose: import OK（バージョン取得不可）")
except ImportError as exc:
    print("cellpose NOT found:", exc)
    sys.exit(1)

try:
    from cellpose import models

    model = models.Cellpose(gpu=False, model_type="cyto2")
    print("モデル読み込み: OK")
except Exception as exc:
    print("モデル読み込み失敗:", exc)
    sys.exit(1)

import numpy as np

dummy = np.random.randint(0, 256, (256, 256), dtype=np.uint8)

try:
    masks, flows, styles, diams = model.eval(
        dummy,
        diameter=150,
        channels=[0, 0],
        cellprob_threshold=-2.0,
    )
    print("model.eval(): OK  mask shape =", masks.shape, "  cells detected =", int(masks.max()))
except Exception as exc:
    print("model.eval() 失敗:", exc)
    sys.exit(1)

print("\n=== Cellpose 動作確認完了 ===")
