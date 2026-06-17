# -*- coding: utf-8 -*-
"""テスト用合成TIFFを生成するスクリプト（細胞の輝度ムラ＋顆粒を模擬）"""

import numpy as np
import tifffile

rng = np.random.default_rng(42)

H, W = 512, 512
img = np.zeros((H, W), dtype=np.float32)

# 細胞全体の緩やかな輝度ムラ（低周波成分）
from scipy.ndimage import gaussian_filter
bg = rng.uniform(0.2, 0.8, (H, W)).astype(np.float32)
bg = gaussian_filter(bg, sigma=60)
bg = (bg - bg.min()) / (bg.max() - bg.min()) * 0.5  # 0〜0.5 の範囲
img += bg

# 顆粒（輝点）を配置
granule_positions = [
    (100, 150), (200, 300), (350, 100), (420, 400),
    (80,  350), (260, 200), (310, 430), (450, 250),
    (180, 460), (390, 310),
]
for (cy, cx) in granule_positions:
    yy, xx = np.ogrid[:H, :W]
    r = rng.uniform(1.5, 3.0)
    spot = np.exp(-((yy - cy)**2 + (xx - cx)**2) / (2 * r**2))
    intensity = rng.uniform(0.4, 0.8)
    img += spot * intensity

# ガウスノイズ
img += rng.normal(0, 0.02, (H, W)).astype(np.float32)
img = np.clip(img, 0, 1)

# uint16 に変換して保存
img_u16 = (img * 65535).astype(np.uint16)
tifffile.imwrite("test_cell.tif", img_u16)
print(f"test_cell.tif を生成しました（顆粒{len(granule_positions)}個）")
print(f"  shape={img_u16.shape}, dtype={img_u16.dtype}")
