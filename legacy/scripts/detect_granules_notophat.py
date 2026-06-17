# -*- coding: utf-8 -*-
"""
フェーズ2: 細胞ごとの顆粒（輝点）検出パイプライン（White Top-Hat なし版）

detect_granules.py との違い:
  - White Top-Hat 補正を行わず、元画像（正規化済み float）を直接 LoG に入力する
  - スクリーニングも元画像の輝度統計量で判定する
  - filter_by_local_contrast は Top-Hat / 開演算の分離を前提とするため無効化
  - 結果は results_notophat/ に保存する

比較目的: White Top-Hat の有無による検出精度の差を評価する

動作確認バージョン:
  cellpose==2.2.3  scikit-image>=0.21  tifffile  numpy  matplotlib
"""

from __future__ import annotations

import os
import sys
import argparse
from pathlib import Path
from dataclasses import dataclass, field

import numpy as np
import tifffile
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "Meiryo"
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.stats import kurtosis, skew
from skimage import exposure, filters, measure, morphology
from skimage.feature import blob_log
from skimage.transform import downscale_local_mean
from skimage.util import img_as_float


# ─────────────────────────────────────────────
# パス定義
# ─────────────────────────────────────────────

SCRIPT_DIR  = Path(__file__).parent.resolve()
SAMPLES_DIR = SCRIPT_DIR / "SGsamples"
MASKS_DIR   = SCRIPT_DIR / "SGmasks"
RESULTS_DIR = SCRIPT_DIR / "results_notophat"


# ─────────────────────────────────────────────
# データクラス
# ─────────────────────────────────────────────

@dataclass
class CellResult:
    """1 細胞の処理結果を保持するデータクラス。"""
    cell_id: int
    bbox: tuple
    passed_screen: bool
    kurtosis: float = 0.0
    skewness: float = 0.0
    blobs: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))


# ─────────────────────────────────────────────
# 1. 画像・マスク読み込み
# ─────────────────────────────────────────────

def load_tiff(path: Path, downsample_factor: int = 1) -> np.ndarray:
    """TIFF を読み込み、2D グレースケール (H, W) を返す。
    ダウンサンプル後は元の dtype にキャストし直し、
    img_as_float が [0, 1] に正規化できるようにする。
    """
    img = tifffile.imread(str(path))
    while img.ndim > 2:
        img = img[0]
    if downsample_factor > 1:
        orig_dtype = img.dtype
        img_ds = downscale_local_mean(img, (downsample_factor, downsample_factor))
        if orig_dtype == np.uint8:
            img = np.clip(img_ds, 0, 255).astype(np.uint8)
        elif orig_dtype == np.uint16:
            img = np.clip(img_ds, 0, 65535).astype(np.uint16)
        else:
            img = img_ds.astype(np.float32)
    return img


def load_mask(path: Path, downsample_factor: int = 1) -> np.ndarray:
    """Cellpose が出力したラベルマスク TIFF を読み込む。"""
    mask = tifffile.imread(str(path)).astype(np.uint16)
    while mask.ndim > 2:
        mask = mask[0]
    if downsample_factor > 1:
        from skimage.transform import resize
        h, w = mask.shape
        new_h, new_w = h // downsample_factor, w // downsample_factor
        mask = resize(mask, (new_h, new_w), order=0, preserve_range=True,
                      anti_aliasing=False).astype(np.uint16)
    return mask


def find_mask_path(tiff_path: Path) -> Path:
    mask_path = MASKS_DIR / (tiff_path.stem + "_mask.tif")
    if not mask_path.exists():
        raise FileNotFoundError(f"マスクが見つかりません: {mask_path}")
    return mask_path


# ─────────────────────────────────────────────
# 2. 統計的スクリーニング
# ─────────────────────────────────────────────

def screen_cells_for_granules(
    img: np.ndarray,
    mask: np.ndarray,
    min_area: int = 100,
    min_max_intensity: float = 0.003,
    kurtosis_threshold: float = 3.0,
    skewness_threshold: float = 1.5,
) -> list[int]:
    """元画像（正規化済み float）の輝度統計量で顆粒を持つ細胞をスクリーニングする。"""
    props = measure.regionprops(mask, intensity_image=img)

    passing_ids = []
    for prop in props:
        if prop.area < min_area:
            continue
        pixels = img[mask == prop.label]
        if pixels.max() < min_max_intensity:
            continue
        kurt = kurtosis(pixels, fisher=True)
        if kurt < kurtosis_threshold:
            continue
        sk = skew(pixels)
        if sk < skewness_threshold:
            continue
        passing_ids.append(prop.label)

    return passing_ids


# ─────────────────────────────────────────────
# 3. LoG 顆粒検出
# ─────────────────────────────────────────────

def detect_granules_log(
    img: np.ndarray,
    min_sigma: float = 1.5,
    max_sigma: float = 10.0,
    num_sigma: int = 15,
    threshold_rel: float = 0.15,
    overlap: float = 0.5,
) -> np.ndarray:
    """LoG ブロブ検出。"""
    blobs = blob_log(
        img,
        min_sigma=min_sigma,
        max_sigma=max_sigma,
        num_sigma=num_sigma,
        threshold_rel=threshold_rel,
        overlap=overlap,
    )
    if blobs.size > 0:
        blobs[:, 2] = blobs[:, 2] * np.sqrt(2)
    else:
        blobs = np.zeros((0, 3))
    print(f"LoG 検出数: {len(blobs)}")
    return blobs


# ─────────────────────────────────────────────
# 4. カスタムフィルタ
# ─────────────────────────────────────────────

def filter_by_edge(
    blobs: np.ndarray,
    img: np.ndarray,
    edge_ratio: float = 0.20,
) -> np.ndarray:
    """背景エッジフィルタ（元画像の Sobel エッジを使用）。"""
    if blobs.size == 0:
        return blobs
    edge_map = filters.sobel(img)
    threshold = edge_map.max() * edge_ratio
    H, W = edge_map.shape
    keep = []
    for blob in blobs:
        yi = int(np.clip(round(blob[0]), 0, H - 1))
        xi = int(np.clip(round(blob[1]), 0, W - 1))
        if edge_map[yi, xi] < threshold:
            keep.append(blob)
    result = np.array(keep) if keep else np.zeros((0, 3))
    print(f"背景エッジフィルタ: {len(blobs) - len(result)} 個除外 → {len(result)} 個残存")
    return result


def filter_collinear_blobs(
    blobs: np.ndarray,
    max_distance: float = 15.0,
    angle_tolerance_deg: float = 15.0,
) -> np.ndarray:
    """直線配列フィルタ。"""
    if len(blobs) < 3:
        return blobs
    pos = blobs[:, :2]
    N = len(pos)
    is_linear = np.zeros(N, dtype=bool)
    tol_cos = np.cos(np.radians(180.0 - angle_tolerance_deg))
    for i in range(N):
        dists = np.linalg.norm(pos - pos[i], axis=1)
        neighbors = np.where((dists > 0) & (dists <= max_distance))[0]
        if len(neighbors) < 2:
            continue
        flagged = False
        for ni in range(len(neighbors)):
            if flagged:
                break
            j = neighbors[ni]
            for k in neighbors[ni + 1:]:
                vj = pos[j] - pos[i]
                vk = pos[k] - pos[i]
                norm_j = np.linalg.norm(vj)
                norm_k = np.linalg.norm(vk)
                if norm_j < 1e-6 or norm_k < 1e-6:
                    continue
                cos_angle = np.dot(vj, vk) / (norm_j * norm_k)
                if cos_angle < tol_cos:
                    flagged = True
                    break
        is_linear[i] = flagged
    kept = blobs[~is_linear]
    print(f"直線配列フィルタ: {is_linear.sum()} 個除外 → {len(kept)} 個残存")
    return kept


# ─────────────────────────────────────────────
# 5. 可視化
# ─────────────────────────────────────────────

def visualize(
    img_raw: np.ndarray,
    img_float: np.ndarray,
    mask: np.ndarray,
    passing_ids: list,
    blobs: np.ndarray,
    save_path: Path | None = None,
) -> None:
    """3 パネル図を生成して保存する。
    パネル構成:
        [0] 元画像 + 全細胞の輪郭（通過=青、非通過=赤）
        [1] 元画像（正規化済み、補正なし）
        [2] 検出結果（通過細胞=青輪郭、非通過=赤輪郭、顆粒=緑円）
    """
    passing_set = set(passing_ids)
    cell_ids = np.unique(mask[mask > 0])

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    axes[0].imshow(img_raw, cmap="gray", interpolation="nearest")
    for cid in cell_ids:
        color = "cyan" if cid in passing_set else "tomato"
        axes[0].contour((mask == cid).astype(np.uint8), levels=[0.5],
                        colors=[color], linewidths=0.8)
    axes[0].set_title("元画像（青=通過、赤=非通過）")
    axes[0].axis("off")

    axes[1].imshow(img_float, cmap="gray", interpolation="nearest")
    axes[1].set_title("元画像（Top-Hat 補正なし）")
    axes[1].axis("off")

    disp = exposure.rescale_intensity(img_as_float(img_raw), out_range=(0, 1))
    disp_rgb = np.stack([disp] * 3, axis=-1)
    axes[2].imshow(disp_rgb, interpolation="nearest")
    for cid in cell_ids:
        color = "cyan" if cid in passing_set else "tomato"
        axes[2].contour((mask == cid).astype(np.uint8), levels=[0.5],
                        colors=[color], linewidths=0.8)
    for blob in blobs:
        y, x, r = blob
        axes[2].add_patch(
            mpatches.Circle((x, y), r, linewidth=1.5, edgecolor="lime", facecolor="none")
        )
    axes[2].set_title(f"検出顆粒: {len(blobs)} 個（緑円）")
    axes[2].axis("off")

    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
        print(f"結果画像を保存しました: {save_path}")
        plt.close(fig)
    else:
        plt.show()
        plt.close(fig)


# ─────────────────────────────────────────────
# 6. メインパイプライン
# ─────────────────────────────────────────────

def run_pipeline(
    tiff_path: Path,
    mask_path: Path,
    downsample_factor: int = 4,
    min_area: int = 50,
    min_max_intensity: float = 0.003,
    kurtosis_threshold: float = 4.5,
    skewness_threshold: float = 1.5,
    min_sigma: float = 2,
    max_sigma: float = 5,
    num_sigma: int = 15,
    threshold_rel: float = 0.2,
    save_path: Path | None = None,
) -> np.ndarray:
    """1 枚の TIFF に対して White Top-Hat なしで全処理を実行する。"""
    print(f"\n{'='*50}")
    print(f"画像  : {tiff_path.name}")
    print(f"マスク: {mask_path.name}")

    # ── 1. 読み込み ──
    img_raw = load_tiff(tiff_path, downsample_factor=downsample_factor)
    mask    = load_mask(mask_path,  downsample_factor=1)
    if img_raw.shape != mask.shape:
        min_h = min(img_raw.shape[0], mask.shape[0])
        min_w = min(img_raw.shape[1], mask.shape[1])
        img_raw = img_raw[:min_h, :min_w]
        mask    = mask[:min_h, :min_w]
    print(f"画像 shape={img_raw.shape}, dtype={img_raw.dtype}")
    print(f"マスク shape={mask.shape}, 細胞数={int(mask.max())}")

    # ── 2. 正規化（Top-Hat なし）──
    img_float = img_as_float(img_raw)
    print(f"画像: max={img_float.max():.4f}, mean={img_float.mean():.6f}")

    # ── 3. 統計的スクリーニング ──
    passing_ids = screen_cells_for_granules(
        img_float,
        mask,
        min_area=min_area,
        min_max_intensity=min_max_intensity,
        kurtosis_threshold=kurtosis_threshold,
        skewness_threshold=skewness_threshold,
    )
    print(f"スクリーニング結果: {len(passing_ids)}/{int(mask.max())} 細胞が通過")
    print(f"  通過 ID: {passing_ids}")

    # ── 4. 全体画像で LoG 検出（通過細胞領域のみ有効）──
    mask_passing = np.isin(mask, passing_ids)
    img_target = np.where(mask_passing, img_float, 0.0)

    blobs = detect_granules_log(
        img_target,
        min_sigma=min_sigma,
        max_sigma=max_sigma,
        num_sigma=num_sigma,
        threshold_rel=threshold_rel,
    )

    # 通過細胞マスク外の blob を除外
    if blobs.size > 0:
        H, W = mask.shape
        kept = []
        for blob in blobs:
            yi = int(np.clip(round(blob[0]), 0, H - 1))
            xi = int(np.clip(round(blob[1]), 0, W - 1))
            if mask_passing[yi, xi]:
                kept.append(blob)
        blobs = np.array(kept) if kept else np.zeros((0, 3))
    print(f"LoG 検出合計（マスク内）: {len(blobs)} 個")

    # ── 5. カスタムフィルタ（局所コントラストフィルタは Top-Hat 前提のため無効）──
    blobs = filter_by_edge(blobs, img_float)
    blobs = filter_collinear_blobs(blobs)
    print(f"最終検出数: {len(blobs)} 個")

    # ── 6. 可視化・保存 ──
    visualize(img_raw, img_float, mask, passing_ids, blobs, save_path=save_path)

    return blobs


# ─────────────────────────────────────────────
# 7. 対話式エントリポイント
# ─────────────────────────────────────────────

def parse_selection(sel: str, n: int) -> list[int]:
    sel = sel.strip().lower()
    if sel == "all":
        return list(range(n))
    indices = []
    for part in sel.split(","):
        part = part.strip()
        if part.isdigit():
            idx = int(part) - 1
            if 0 <= idx < n:
                indices.append(idx)
    return sorted(set(indices))


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    tiff_files = sorted([
        p for p in SAMPLES_DIR.iterdir()
        if p.suffix.lower() in {".tif", ".tiff"}
    ])
    available = []
    for p in tiff_files:
        try:
            find_mask_path(p)
            available.append(p)
        except FileNotFoundError:
            pass

    if not available:
        print("[ERROR] SGmasks/ にマスクファイルが見つかりません。")
        print("        先に run_cellpose.py を実行してください。")
        sys.exit(1)

    print("=== 細胞内顆粒検出ツール（White Top-Hat なし版）===")
    print(f"サンプルフォルダ: {SAMPLES_DIR}")
    print(f"結果保存フォルダ: {RESULTS_DIR}")
    print("\n--- 解析するファイルを選んでください ---")
    for i, p in enumerate(available, start=1):
        print(f"  {i}: {p.name}")
    print("  （複数選択: カンマ区切り例 '1,3' / 全選択: 'all'）")

    while True:
        sel = input("\n番号を入力してください: ").strip()
        indices = parse_selection(sel, len(available))
        if indices:
            break
        print("  正しい番号を入力してください。")

    selected = [available[i] for i in indices]
    print(f"\n選択: {', '.join(p.name for p in selected)}")

    for tiff_path in selected:
        mask_path = find_mask_path(tiff_path)
        save_path = RESULTS_DIR / (tiff_path.stem + "_result_notophat.png")

        blobs = run_pipeline(
            tiff_path=tiff_path,
            mask_path=mask_path,
            save_path=save_path,
        )
        print(f"→ 完了: {len(blobs)} 個の顆粒を検出")
        print(f"   結果画像: {save_path}")

    print("\n=== すべての解析が完了しました ===")


if __name__ == "__main__":
    main()
