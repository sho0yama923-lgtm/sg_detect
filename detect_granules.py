# -*- coding: utf-8 -*-
"""
フェーズ2: 細胞ごとの顆粒（輝点）検出パイプライン

処理フロー:
  1. TIFF 画像と Cellpose マスクを読み込む
  2. マスクから各細胞 ROI を切り出す
  3. 細胞ごとに統計量（尖度・歪度）でスクリーニング
     → 輝点のない明るい細胞（偽陽性候補）を除外
  4. スクリーニングを通過した細胞に対して輝度むら補正 + LoG 顆粒検出
  5. 全細胞の結果を元画像座標に集約して可視化・保存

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
RESULTS_DIR = SCRIPT_DIR / "results"


# ─────────────────────────────────────────────
# データクラス
# ─────────────────────────────────────────────

@dataclass
class CellResult:
    """1 細胞の処理結果を保持するデータクラス。"""
    cell_id: int
    bbox: tuple          # (row_min, col_min, row_max, col_max) 元画像座標
    passed_screen: bool  # スクリーニングを通過したか
    kurtosis: float = 0.0
    skewness: float = 0.0
    # 顆粒座標は元画像座標 [y, x, radius] で格納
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
    """Cellpose が出力したラベルマスク TIFF を読み込む。
    戻り値は uint16 の 2D ラベル画像（背景=0、細胞 ID=1〜N）。
    downsample_factor は load_tiff と揃える必要がある。
    マスクは最近傍補間（mode='reflect' ではなく整数ラベル保持）で縮小する。
    """
    mask = tifffile.imread(str(path)).astype(np.uint16)
    while mask.ndim > 2:
        mask = mask[0]
    if downsample_factor > 1:
        # ラベル画像は平均で縮小すると ID が壊れるため最近傍で縮小する
        from skimage.transform import resize
        h, w = mask.shape
        new_h, new_w = h // downsample_factor, w // downsample_factor
        mask = resize(mask, (new_h, new_w), order=0, preserve_range=True,
                      anti_aliasing=False).astype(np.uint16)
    return mask


def find_mask_path(tiff_path: Path) -> Path:
    """TIFF ファイルパスに対応するマスクファイルのパスを返す。
    例: SGsamples/sample1.tif → SGmasks/sample1_mask.tif
    マスクが存在しない場合は FileNotFoundError を送出する。
    """
    mask_path = MASKS_DIR / (tiff_path.stem + "_mask.tif")
    if not mask_path.exists():
        raise FileNotFoundError(f"マスクが見つかりません: {mask_path}")
    return mask_path


# ─────────────────────────────────────────────
# 2. 前処理：White Top-Hat 変換
# ─────────────────────────────────────────────

def correct_uneven_illumination(
    img_raw: np.ndarray,
    disk_radius: int = 25,
) -> tuple[np.ndarray, np.ndarray]:
    """モルフォロジー開演算による White Top-Hat 変換で輝度むらを補正する。

    White Top-Hat = 元画像 - 開演算画像
        開演算（erosion → dilation）は顆粒より大きい disk で行うため、
        顆粒のような小さい突出は開演算後に消え、Top-Hat に残る。

    Parameters
    ----------
    img_raw     : 入力グレースケール画像（任意 dtype）
    disk_radius : 構造要素の半径 [px]。顆粒の最大半径より大きく、
                  細胞の半径より小さい値を設定する（デフォルト 25px）。

    Returns
    -------
    img_tophat : White Top-Hat 補正後画像（float64, [0, 1] 近傍）
    img_opened : 開演算で得た背景推定画像（float64）
    """
    img_f = img_as_float(img_raw)
    selem = morphology.disk(disk_radius)
    img_opened = morphology.opening(img_f, selem)
    img_tophat = img_f - img_opened
    return img_tophat, img_opened


# ─────────────────────────────────────────────
# 3. 細胞 ROI 抽出
# ─────────────────────────────────────────────

def get_cell_bboxes(mask: np.ndarray) -> dict[int, tuple]:
    """マスクから各細胞 ID のバウンディングボックスを計算して返す。
    戻り値: {cell_id: (row_min, col_min, row_max, col_max)}
    """
    pass


def crop_cell(
    img: np.ndarray,
    mask: np.ndarray,
    cell_id: int,
    bbox: tuple,
    padding: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """指定 cell_id の細胞を bbox + padding でクロップして返す。
    戻り値: (cell_img, cell_mask_binary)
        cell_img        : クロップした元画像（float）
        cell_mask_binary: クロップ領域内でその細胞に属するピクセルが True
    padding がマスク範囲外にはみ出す場合はクリッピングする。
    """
    pass


# ─────────────────────────────────────────────
# 4. 統計的スクリーニング
# ─────────────────────────────────────────────

def screen_cells_for_granules(
    img_tophat: np.ndarray,
    mask: np.ndarray,
    min_area: int = 100,
    min_max_intensity: float = 0.003,
    kurtosis_threshold: float = 3.0,
    skewness_threshold: float = 1.5,
) -> list[int]:
    """Top-Hat 画像と Cellpose マスクを用いて顆粒を持つ細胞をスクリーニングする。

    skimage.measure.regionprops でマスク内の各細胞の領域を取得し、
    以下の条件をすべて満たす細胞 ID のリストを返す。

    条件:
      1. 面積 >= min_area [px]
      2. 細胞内 Top-Hat 最大値 >= min_max_intensity
      3. 尖度 (kurtosis, fisher=True) >= kurtosis_threshold
      4. 歪度 (skewness)             >= skewness_threshold

    Parameters
    ----------
    img_tophat        : correct_uneven_illumination で得た Top-Hat 画像
    mask              : Cellpose ラベルマスク（背景=0、細胞 ID=1〜N）
    min_area          : 最小面積フィルタ [px]（ノイズ小領域を除外）
    min_max_intensity : 細胞内最大輝度の下限（信号のない暗い細胞を除外）
    kurtosis_threshold: 尖度の下限（輝点のない細胞は尖度が低い）
    skewness_threshold: 歪度の下限（輝点のない細胞は右裾が薄い）

    Returns
    -------
    passing_ids : 条件を満たした細胞 ID のリスト
    """
    props = measure.regionprops(mask, intensity_image=img_tophat)

    passing_ids = []
    for prop in props:
        # 条件 1: 面積
        if prop.area < min_area:
            continue

        # 各細胞に属するピクセル値を取得
        pixels = img_tophat[mask == prop.label]

        # 条件 2: 最大値
        if pixels.max() < min_max_intensity:
            continue

        # 条件 3: 尖度
        kurt = kurtosis(pixels, fisher=True)
        if kurt < kurtosis_threshold:
            continue

        # 条件 4: 歪度
        sk = skew(pixels)
        if sk < skewness_threshold:
            continue

        passing_ids.append(prop.label)

    return passing_ids


# ─────────────────────────────────────────────
# 5. 輝度むら補正（細胞内スコープ、次フェーズで実装）
# ─────────────────────────────────────────────

def correct_illumination(
    cell_img: np.ndarray,
    cell_mask: np.ndarray,
    bg_sigma: int = 30,
    erode_radius: int = 5,
) -> np.ndarray:
    """細胞領域内の輝度むらをモルフォロジー侵食 + ガウシアン背景推定で補正する。
    cell_mask 外のピクセルは 0 にマスクして背景推定に混入しないようにする。
    戻り値: 補正後の float 画像（[0, 1] スケール）
    """
    pass


# ─────────────────────────────────────────────
# 6. LoG 顆粒検出
# ─────────────────────────────────────────────

def detect_granules_log(
    img: np.ndarray,
    min_sigma: float = 1.5,
    max_sigma: float = 10.0,
    num_sigma: int = 15,
    threshold_rel: float = 0.15,
    overlap: float = 0.5,
) -> np.ndarray:
    """img_target マスク済み Top-Hat 画像に対して LoG ブロブ検出を行う。

    Parameters
    ----------
    img           : 非通過領域を 0 でマスクした Top-Hat 画像（float）
    min_sigma     : 最小スケール [px]（顆粒最小半径 ≒ min_sigma * √2）
    max_sigma     : 最大スケール [px]
    num_sigma     : sigma のステップ数
    threshold_rel : LoG 応答の最大値に対する相対閾値
    overlap       : ブロブ重複許容率

    Returns
    -------
    blobs : ndarray shape (N, 3) = [y, x, radius_px]
    """
    blobs = blob_log(
        img,
        min_sigma=min_sigma,
        max_sigma=max_sigma,
        num_sigma=num_sigma,
        threshold_rel=threshold_rel,
        overlap=overlap,
    )
    if blobs.size > 0:
        blobs[:, 2] = blobs[:, 2] * np.sqrt(2)  # sigma → 半径に変換
    else:
        blobs = np.zeros((0, 3))
    print(f"LoG 検出数: {len(blobs)}")
    return blobs


# ─────────────────────────────────────────────
# 7. カスタムフィルタ
# ─────────────────────────────────────────────

def filter_by_local_contrast(
    blobs: np.ndarray,
    img_tophat: np.ndarray,
    img_opened: np.ndarray,
    contrast_ratio: float = 0.08,
    min_intensity: float = 0.003,
) -> np.ndarray:
    """局所コントラストフィルタ。

    各 blob 中心について以下の条件を両方満たすものを残す。
      - img_tophat[y,x] >= contrast_ratio * img_opened[y,x]  (背景の8%以上明るい)
      - img_tophat[y,x] >= min_intensity                     (絶対輝度 0.003 以上)

    Parameters
    ----------
    blobs          : LoG 検出結果 shape (N, 3)
    img_tophat     : White Top-Hat 画像
    img_opened     : 開演算背景画像（img_raw_float - img_tophat）
    contrast_ratio : 背景に対する相対コントラスト閾値
    min_intensity  : 絶対輝度の下限
    """
    if blobs.size == 0:
        return blobs
    H, W = img_tophat.shape
    keep = []
    for blob in blobs:
        yi = int(np.clip(round(blob[0]), 0, H - 1))
        xi = int(np.clip(round(blob[1]), 0, W - 1))
        tophat_val = img_tophat[yi, xi]
        bg_val     = img_opened[yi, xi]
        if tophat_val >= contrast_ratio * bg_val and tophat_val >= min_intensity:
            keep.append(blob)
    result = np.array(keep) if keep else np.zeros((0, 3))
    print(f"局所コントラストフィルタ: {len(blobs) - len(result)} 個除外 → {len(result)} 個残存")
    return result


def filter_by_edge(
    blobs: np.ndarray,
    img_opened: np.ndarray,
    edge_ratio: float = 0.20,
) -> np.ndarray:
    """背景エッジフィルタ。

    img_opened に Sobel フィルタをかけてエッジマップを生成し、
    エッジ強度が max_edge * edge_ratio 以上の位置にある blob を除外する。
    下限値は設けない（全 blob を対象として上限だけで判定）。

    Parameters
    ----------
    blobs      : フィルタ対象の blob 配列 shape (N, 3)
    img_opened : 開演算背景画像（Sobel の入力）
    edge_ratio : 最大エッジ強度に対する閾値割合
    """
    if blobs.size == 0:
        return blobs
    edge_map = filters.sobel(img_opened)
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
    """直線配列フィルタ。

    各 blob i に対して半径 max_distance 内の近傍 blob を探索し、
    i を挟んで角度差が (180° - angle_tolerance_deg) 以上になるペア (j, k) が
    存在する場合、blob i を線状ノイズとみなして除外する。

    155°〜180° の判定は angle_tolerance_deg=25 に対応する。

    Parameters
    ----------
    max_distance       : 近傍とみなす最大距離 [px]
    angle_tolerance_deg: 直線とみなす角度許容幅 [度]（デフォルト 25 → 155°〜180°）
    """
    if len(blobs) < 3:
        return blobs
    pos = blobs[:, :2]
    N = len(pos)
    is_linear = np.zeros(N, dtype=bool)
    # cos(180° - tolerance) を閾値とする（内積がこれ以下 → 逆方向 → 直線上）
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
# 8. 座標変換（将来の細胞内スコープ拡張用・現在は未使用）
# ─────────────────────────────────────────────

def local_to_global(
    blobs_local: np.ndarray,
    bbox: tuple,
    padding: int = 10,
) -> np.ndarray:
    """クロップ画像内のローカル座標を元画像のグローバル座標に変換する。
    戻り値: ndarray shape (N, 3) = [y_global, x_global, radius_px]
    """
    pass


# ─────────────────────────────────────────────
# 9. 可視化
# ─────────────────────────────────────────────

def visualize(
    img_raw: np.ndarray,
    img_tophat: np.ndarray,
    mask: np.ndarray,
    passing_ids: list,
    blobs: np.ndarray,
    save_path: Path | None = None,
) -> None:
    """3 パネル図を生成して保存する。

    パネル構成:
        [0] 元画像 + 全細胞の輪郭（通過=青、非通過=赤）
        [1] Top-Hat 補正後
        [2] 検出結果（通過細胞=青輪郭、非通過=赤輪郭、顆粒=緑円）
    """
    passing_set = set(passing_ids)
    cell_ids = np.unique(mask[mask > 0])

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # ── パネル 0: 元画像 + 細胞輪郭 ──
    axes[0].imshow(img_raw, cmap="gray", interpolation="nearest")
    for cid in cell_ids:
        color = "cyan" if cid in passing_set else "tomato"
        axes[0].contour((mask == cid).astype(np.uint8), levels=[0.5],
                        colors=[color], linewidths=0.8)
    axes[0].set_title("元画像（青=通過、赤=非通過）")
    axes[0].axis("off")

    # ── パネル 1: Top-Hat 補正後 ──
    axes[1].imshow(img_tophat, cmap="gray", interpolation="nearest")
    axes[1].set_title("Top-Hat 補正後")
    axes[1].axis("off")

    # ── パネル 2: 検出結果 ──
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
# 10. メインパイプライン
# ─────────────────────────────────────────────

def run_pipeline(
    tiff_path: Path,
    mask_path: Path,
    downsample_factor: int = 4,
    disk_radius: int = 30,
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
    """1 枚の TIFF に対してフェーズ2 の全処理を実行する。

    処理順序:
        load_tiff / load_mask
        → correct_uneven_illumination  (White Top-Hat)
        → screen_cells_for_granules    (統計的スクリーニング)
        → img_target 生成              (通過細胞のみのマスク)
        → detect_granules_log          (LoG 顆粒検出)
        → filter_by_local_contrast     (局所コントラストフィルタ)
        → filter_by_edge               (背景エッジフィルタ)
        → filter_collinear_blobs       (直線配列フィルタ)
        → visualize / save

    Returns
    -------
    blobs : 最終的な顆粒検出結果 shape (N, 3) = [y, x, radius_px]
    """
    print(f"\n{'='*50}")
    print(f"画像  : {tiff_path.name}")
    print(f"マスク: {mask_path.name}")

    # ── 1. 読み込み ──
    # マスクは run_cellpose.py が downsample 済み画像で推論して保存しているため
    # すでに img_raw と同じ解像度になっている → downsample_factor=1 で読む
    img_raw = load_tiff(tiff_path, downsample_factor=downsample_factor)
    mask    = load_mask(mask_path,  downsample_factor=1)
    # downscale_local_mean と // 除算で端数が生じる場合に小さい方へ揃える
    if img_raw.shape != mask.shape:
        min_h = min(img_raw.shape[0], mask.shape[0])
        min_w = min(img_raw.shape[1], mask.shape[1])
        img_raw = img_raw[:min_h, :min_w]
        mask    = mask[:min_h, :min_w]
    print(f"画像 shape={img_raw.shape}, dtype={img_raw.dtype}")
    print(f"マスク shape={mask.shape}, 細胞数={int(mask.max())}")

    # ── 2. White Top-Hat 前処理 ──
    img_tophat, img_opened = correct_uneven_illumination(img_raw, disk_radius=disk_radius)
    print(f"TopHat: max={img_tophat.max():.4f}, mean={img_tophat.mean():.6f}")

    # ── 3. 統計的スクリーニング ──
    passing_ids = screen_cells_for_granules(
        img_tophat,
        mask,
        min_area=min_area,
        min_max_intensity=min_max_intensity,
        kurtosis_threshold=kurtosis_threshold,
        skewness_threshold=skewness_threshold,
    )
    print(f"スクリーニング結果: {len(passing_ids)}/{int(mask.max())} 細胞が通過")
    print(f"  通過 ID: {passing_ids}")

    # ── 4 & 5. 全体画像で LoG 検出（通過細胞領域のみ有効）──
    # スクリーニング通過細胞の領域だけを TopHat 画像から抜き出し、
    # 1 回の blob_log で全体を処理する。
    mask_passing = np.isin(mask, passing_ids)
    img_target = np.where(mask_passing, img_tophat, 0.0)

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

    # ── 6. カスタムフィルタ ──
    blobs = filter_by_local_contrast(blobs, img_tophat, img_opened)
    blobs = filter_by_edge(blobs, img_opened)
    blobs = filter_collinear_blobs(blobs)
    print(f"最終検出数: {len(blobs)} 個")


    # ── 7. 可視化・保存 ──
    visualize(img_raw, img_tophat, mask, passing_ids, blobs, save_path=save_path)

    return blobs


# ─────────────────────────────────────────────
# 11. 対話式エントリポイント
# ─────────────────────────────────────────────

def parse_selection(sel: str, n: int) -> list[int]:
    """番号入力をパースして 0 始まりインデックスのリストを返す。
    例: "1,3,5" → [0,2,4]  /  "all" → [0,1,...,n-1]
    """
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
    """対話式メニューで処理ファイルを選択して run_pipeline を呼び出す。"""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # マスクが存在するファイルのみリストアップ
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

    print("=== 細胞内顆粒検出ツール ===")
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
        save_path = RESULTS_DIR / (tiff_path.stem + "_result.png")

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
