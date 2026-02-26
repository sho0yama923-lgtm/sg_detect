import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # Anaconda環境でのOpenMP競合を回避

import sys
print("Python:", sys.version)

try:
    import cellpose
    # cellpose 2.x は __version__ を持たない場合があるため importlib で取得
    try:
        from importlib.metadata import version
        print("cellpose version:", version("cellpose"))
    except Exception:
        print("cellpose: インポート OK（バージョン取得不可）")
except ImportError as e:
    print("cellpose NOT found:", e)
    sys.exit(1)

try:
    from cellpose import models
    model = models.Cellpose(gpu=False, model_type="cyto2")
    print("モデルロード: OK")
except Exception as e:
    print("モデルロード失敗:", e)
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
except Exception as e:
    print("model.eval() 失敗:", e)
    sys.exit(1)

print("\n=== Cellpose 動作確認 完了 ===")
