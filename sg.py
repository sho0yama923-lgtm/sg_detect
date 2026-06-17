# -*- coding: utf-8 -*-
"""蛍光顕微鏡画像からストレス顆粒候補を検出するスクリプト。

``SGsamples/`` の TIFF 画像と、``SGmasks/`` の Cellpose ラベルマスクを入力にする。
細胞内のゆっくりした輝度むらを補正したうえで点状の高輝度構造を検出し、
確認用の PNG 画像を ``results/`` に保存する。
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "Meiryo"

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from scipy import ndimage
from scipy.stats import kurtosis, skew
from skimage import exposure, filters, measure, morphology
from skimage.feature import blob_log
from skimage.transform import downscale_local_mean
from skimage.util import img_as_float


SCRIPT_DIR = Path(__file__).parent.resolve()
SAMPLES_DIR = SCRIPT_DIR / "SGsamples"
MASKS_DIR = SCRIPT_DIR / "SGmasks"
RESULTS_DIR = SCRIPT_DIR / "results"
TIFF_EXTENSIONS = {".tif", ".tiff"}


def load_tiff(path: Path, downsample_factor: int = 1) -> np.ndarray:
    """TIFF を 2 次元グレースケール画像として読み込む。"""
    img = tifffile.imread(str(path))
    while img.ndim > 2:
        img = img[0]
    if downsample_factor > 1:
        img = downscale_local_mean(img, (downsample_factor, downsample_factor))
    return img


def load_mask(path: Path) -> np.ndarray:
    """Cellpose のラベルマスクを 2 次元配列として読み込む。"""
    mask = tifffile.imread(str(path)).astype(np.uint16)
    while mask.ndim > 2:
        mask = mask[0]
    return mask


def find_mask_path(tiff_path: Path) -> Path:
    """サンプル画像に対応するマスクファイルのパスを返す。"""
    mask_path = MASKS_DIR / f"{tiff_path.stem}_mask.tif"
    if not mask_path.exists():
        raise FileNotFoundError(f"マスクファイルが見つかりません: {mask_path}")
    return mask_path


def correct_uneven_illumination(
    img_raw: np.ndarray,
    disk_radius: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """White top-hat 変換で広い背景成分を取り除く。"""
    img_f = img_as_float(img_raw)
    background = morphology.opening(img_f, morphology.disk(disk_radius))
    tophat = img_f - background
    return tophat, background


def screen_cells_for_granules(
    img_tophat: np.ndarray,
    mask: np.ndarray,
    min_area: int = 0,
    min_max_intensity: float = 0.003,
    kurtosis_threshold: float = 4.0,
    skewness_threshold: float = 0.0,
) -> list[int]:
    """輝点を含む可能性が高い細胞を、輝度分布の統計量で選別する。"""
    passing_ids: list[int] = []
    for prop in measure.regionprops(mask):
        if prop.area < min_area:
            continue

        pixels = img_tophat[mask == prop.label]
        if pixels.size == 0 or pixels.max() < min_max_intensity:
            continue

        if kurtosis(pixels, fisher=True) < kurtosis_threshold:
            continue
        if skew(pixels) < skewness_threshold:
            continue

        passing_ids.append(prop.label)

    return passing_ids


def correct_illumination(
    cell_img: np.ndarray,
    cell_mask: np.ndarray,
    bg_sigma: int = 12,
    erode_radius: int = 2,
) -> np.ndarray:
    """細胞内の局所背景とノイズ量で正規化したスコア画像を作る。"""
    mask = cell_mask.astype(bool)
    if not mask.any():
        return np.zeros_like(cell_img, dtype=np.float64)

    core_mask = mask
    if erode_radius > 0:
        eroded = morphology.erosion(mask, morphology.disk(erode_radius))
        if eroded.any():
            core_mask = eroded

    img = img_as_float(cell_img)
    weights = core_mask.astype(np.float64)
    weighted_img = img * weights

    eps = 1e-8
    norm = ndimage.gaussian_filter(weights, sigma=bg_sigma, mode="nearest")
    local_bg = ndimage.gaussian_filter(weighted_img, sigma=bg_sigma, mode="nearest")
    local_bg = local_bg / np.maximum(norm, eps)

    residual = img - local_bg
    abs_residual = np.abs(residual) * weights
    local_mad = ndimage.gaussian_filter(abs_residual, sigma=bg_sigma, mode="nearest")
    local_mad = local_mad / np.maximum(norm, eps)
    local_sigma = 1.4826 * local_mad

    score = residual / np.maximum(local_sigma, eps)
    return np.where(mask, np.maximum(score, 0.0), 0.0)


def build_cell_score_image(
    img_tophat: np.ndarray,
    mask: np.ndarray,
    bg_sigma: int = 12,
    erode_radius: int = 2,
) -> np.ndarray:
    """細胞ごとに局所 z-score 化した検出用画像を作る。"""
    score = np.zeros_like(img_tophat, dtype=np.float64)

    for prop in measure.regionprops(mask):
        min_row, min_col, max_row, max_col = prop.bbox
        pad = int(max(3 * bg_sigma, 8))
        r0 = max(min_row - pad, 0)
        c0 = max(min_col - pad, 0)
        r1 = min(max_row + pad, mask.shape[0])
        c1 = min(max_col + pad, mask.shape[1])

        cell_mask = mask[r0:r1, c0:c1] == prop.label
        cell_score = correct_illumination(
            img_tophat[r0:r1, c0:c1],
            cell_mask,
            bg_sigma=bg_sigma,
            erode_radius=erode_radius,
        )
        score[r0:r1, c0:c1][cell_mask] = cell_score[cell_mask]

    return score


def detect_granules_log(
    img: np.ndarray,
    min_sigma: float = 2.0,
    max_sigma: float = 4.0,
    num_sigma: int = 15,
    threshold_rel: float = 0.32,
    overlap: float = 0.5,
) -> np.ndarray:
    """LoG フィルタで点状の高輝度構造を検出する。"""
    blobs = blob_log(
        img,
        min_sigma=min_sigma,
        max_sigma=max_sigma,
        num_sigma=num_sigma,
        threshold_rel=threshold_rel,
        overlap=overlap,
    )
    if blobs.size == 0:
        return np.zeros((0, 3))

    blobs[:, 2] = blobs[:, 2] * np.sqrt(2)
    return blobs


def filter_by_local_contrast(
    blobs: np.ndarray,
    img_score: np.ndarray,
    img_tophat: np.ndarray,
    min_score: float = 3.5,
    min_score_delta: float = 2.2,
    min_intensity: float = 0.003,
) -> np.ndarray:
    """blob 内のピークが周辺リングより十分に高い候補だけを残す。"""
    if blobs.size == 0:
        return blobs

    height, width = img_score.shape
    keep = []

    for blob in blobs:
        y, x, radius = blob
        inner_radius = max(float(radius), 2.0)
        outer_radius = inner_radius + 4.0

        r0 = max(int(np.floor(y - outer_radius)), 0)
        r1 = min(int(np.ceil(y + outer_radius)) + 1, height)
        c0 = max(int(np.floor(x - outer_radius)), 0)
        c1 = min(int(np.ceil(x + outer_radius)) + 1, width)

        yy, xx = np.ogrid[r0:r1, c0:c1]
        dist2 = (yy - y) ** 2 + (xx - x) ** 2
        inner = dist2 <= inner_radius**2
        ring = (dist2 > inner_radius**2) & (dist2 <= outer_radius**2)

        score_patch = img_score[r0:r1, c0:c1]
        tophat_patch = img_tophat[r0:r1, c0:c1]
        peak_score = float(np.max(score_patch[inner])) if np.any(inner) else 0.0
        peak_intensity = float(np.max(tophat_patch[inner])) if np.any(inner) else 0.0
        ring_level = float(np.median(score_patch[ring])) if np.any(ring) else 0.0

        if (
            peak_score >= min_score
            and peak_score - ring_level >= min_score_delta
            and peak_intensity >= min_intensity
        ):
            keep.append(blob)

    return np.array(keep) if keep else np.zeros((0, 3))


def filter_by_edge(
    blobs: np.ndarray,
    background: np.ndarray,
    edge_ratio: float = 0.20,
) -> np.ndarray:
    """背景の強いエッジ上にある候補を除外する。"""
    if blobs.size == 0:
        return blobs

    edge_map = filters.sobel(background)
    threshold = edge_map.max() * edge_ratio
    height, width = edge_map.shape
    keep = []

    for blob in blobs:
        yi = int(np.clip(round(blob[0]), 0, height - 1))
        xi = int(np.clip(round(blob[1]), 0, width - 1))
        if edge_map[yi, xi] < threshold:
            keep.append(blob)

    return np.array(keep) if keep else np.zeros((0, 3))


def filter_collinear_blobs(
    blobs: np.ndarray,
    max_distance: float = 20.0,
    angle_tolerance_deg: float = 15.0,
) -> np.ndarray:
    """短い直線状に並ぶ候補を撮像由来のアーティファクトとして抑制する。"""
    if len(blobs) < 3:
        return blobs

    positions = blobs[:, :2]
    is_linear = np.zeros(len(positions), dtype=bool)
    tol_cos = np.cos(np.radians(180.0 - angle_tolerance_deg))

    for i, center in enumerate(positions):
        dists = np.linalg.norm(positions - center, axis=1)
        neighbors = np.where((dists > 0) & (dists <= max_distance))[0]
        if len(neighbors) < 2:
            continue

        for j_index, j in enumerate(neighbors):
            for k in neighbors[j_index + 1 :]:
                vj = positions[j] - center
                vk = positions[k] - center
                norm = np.linalg.norm(vj) * np.linalg.norm(vk)
                if norm < 1e-6:
                    continue
                if np.dot(vj, vk) / norm < tol_cos:
                    is_linear[i] = True
                    break
            if is_linear[i]:
                break

    return blobs[~is_linear]


def apply_filter(
    label: str,
    blobs: np.ndarray,
    filter_func,
    *args,
    **kwargs,
) -> np.ndarray:
    """フィルタを適用し、除外数を同じ形式で表示する。"""
    before = len(blobs)
    filtered = filter_func(blobs, *args, **kwargs)
    print(f"{label}: {before - len(filtered)} 個除外、{len(filtered)} 個残存")
    return filtered


def visualize(
    img_raw: np.ndarray,
    img_tophat: np.ndarray,
    mask: np.ndarray,
    passing_ids: list[int],
    blobs: np.ndarray,
    save_path: Path | None = None,
) -> None:
    """1 枚の画像について確認用の 3 パネル図を保存する。"""
    passing_set = set(passing_ids)
    cell_ids = np.unique(mask[mask > 0])

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    axes[0].imshow(img_raw, cmap="gray", interpolation="nearest")
    for cell_id in cell_ids:
        color = "cyan" if cell_id in passing_set else "tomato"
        axes[0].contour((mask == cell_id).astype(np.uint8), levels=[0.5], colors=[color], linewidths=0.8)
    axes[0].set_title("入力画像と細胞マスク")
    axes[0].axis("off")

    axes[1].imshow(img_tophat, cmap="gray", interpolation="nearest")
    axes[1].set_title("White top-hat 補正後")
    axes[1].axis("off")

    display = exposure.rescale_intensity(img_as_float(img_raw), out_range=(0, 1))
    display_rgb = np.stack([display] * 3, axis=-1)
    axes[2].imshow(display_rgb, interpolation="nearest")
    for cell_id in cell_ids:
        color = "cyan" if cell_id in passing_set else "tomato"
        axes[2].contour((mask == cell_id).astype(np.uint8), levels=[0.5], colors=[color], linewidths=0.8)
    for y, x, radius in blobs:
        axes[2].add_patch(
            mpatches.Circle((x, y), radius, linewidth=1.5, edgecolor="lime", facecolor="none")
        )
    axes[2].set_title(f"検出された輝点: {len(blobs)}")
    axes[2].axis("off")

    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
        print(f"結果画像を保存しました: {save_path}")
    else:
        plt.show()
    plt.close(fig)


def run_pipeline(
    tiff_path: Path,
    mask_path: Path,
    downsample_factor: int = 4,
    disk_radius: int = 30,
    bg_sigma: int = 12,
    erode_radius: int = 2,
    min_area: int = 0,
    min_max_intensity: float = 0.003,
    kurtosis_threshold: float = 4.0,
    skewness_threshold: float = 0.0,
    min_sigma: float = 2.0,
    max_sigma: float = 4.0,
    num_sigma: int = 15,
    threshold_rel: float = 0.32,
    min_score: float = 3.5,
    min_score_delta: float = 2.2,
    save_path: Path | None = None,
) -> np.ndarray:
    """1 枚の TIFF 画像とラベルマスクに対して検出処理を実行する。"""
    print(f"\n{'=' * 50}")
    print(f"画像  : {tiff_path.name}")
    print(f"マスク: {mask_path.name}")

    img_raw = load_tiff(tiff_path, downsample_factor=downsample_factor)
    mask = load_mask(mask_path)

    if img_raw.shape != mask.shape:
        min_h = min(img_raw.shape[0], mask.shape[0])
        min_w = min(img_raw.shape[1], mask.shape[1])
        img_raw = img_raw[:min_h, :min_w]
        mask = mask[:min_h, :min_w]

    print(f"画像 shape={img_raw.shape}, dtype={img_raw.dtype}")
    print(f"マスク shape={mask.shape}, 細胞数={int(mask.max())}")

    img_tophat, background = correct_uneven_illumination(img_raw, disk_radius=disk_radius)
    img_score = build_cell_score_image(img_tophat, mask, bg_sigma=bg_sigma, erode_radius=erode_radius)
    score_mean = float(img_score[mask > 0].mean()) if np.any(mask > 0) else 0.0
    print(f"TopHat max={img_tophat.max():.4f}, mean={img_tophat.mean():.6f}")
    print(f"Score  max={img_score.max():.4f}, mean={score_mean:.6f}")

    passing_ids = screen_cells_for_granules(
        img_tophat,
        mask,
        min_area=min_area,
        min_max_intensity=min_max_intensity,
        kurtosis_threshold=kurtosis_threshold,
        skewness_threshold=skewness_threshold,
    )
    print(f"スクリーニング通過細胞: {len(passing_ids)}/{int(mask.max())}")
    print(f"通過 ID             : {passing_ids}")

    passing_mask = np.isin(mask, passing_ids)
    img_target = np.where(passing_mask, img_score, 0.0)

    blobs = detect_granules_log(
        img_target,
        min_sigma=min_sigma,
        max_sigma=max_sigma,
        num_sigma=num_sigma,
        threshold_rel=threshold_rel,
    )
    print(f"LoG 候補数: {len(blobs)}")

    if blobs.size > 0:
        height, width = mask.shape
        kept = []
        for blob in blobs:
            yi = int(np.clip(round(blob[0]), 0, height - 1))
            xi = int(np.clip(round(blob[1]), 0, width - 1))
            if passing_mask[yi, xi]:
                kept.append(blob)
        blobs = np.array(kept) if kept else np.zeros((0, 3))
    print(f"通過細胞内の候補数: {len(blobs)}")

    blobs = apply_filter(
        "局所コントラスト",
        blobs,
        filter_by_local_contrast,
        img_score,
        img_tophat,
        min_score=min_score,
        min_score_delta=min_score_delta,
        min_intensity=min_max_intensity,
    )
    blobs = apply_filter("背景エッジ", blobs, filter_by_edge, background)
    blobs = apply_filter("直線配列", blobs, filter_collinear_blobs)
    print(f"最終検出数        : {len(blobs)}")

    visualize(img_raw, img_tophat, mask, passing_ids, blobs, save_path=save_path)
    return blobs


def parse_selection(selection: str, count: int) -> list[int]:
    """``1,3`` や ``all`` のような選択入力を解析する。"""
    normalized = selection.strip().lower()
    if normalized == "all":
        return list(range(count))

    indices = []
    for part in normalized.split(","):
        token = part.strip()
        if token.isdigit():
            index = int(token) - 1
            if 0 <= index < count:
                indices.append(index)
    return sorted(set(indices))


def collect_available_samples() -> list[Path]:
    """対応するマスクが存在する TIFF サンプルだけを列挙する。"""
    if not SAMPLES_DIR.exists():
        return []

    samples = sorted(path for path in SAMPLES_DIR.iterdir() if path.suffix.lower() in TIFF_EXTENSIONS)
    return [path for path in samples if (MASKS_DIR / f"{path.stem}_mask.tif").exists()]


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    available = collect_available_samples()

    if not available:
        print(f"[ERROR] {SAMPLES_DIR} と {MASKS_DIR} に対応する画像/マスクの組がありません。")
        print("        先に run_cellpose.py を実行するか、SGmasks/ に *_mask.tif を配置してください。")
        sys.exit(1)

    print("=== ストレス顆粒検出 ===")
    print(f"サンプル: {SAMPLES_DIR}")
    print(f"マスク  : {MASKS_DIR}")
    print(f"結果    : {RESULTS_DIR}")
    print("\n--- 解析するファイルを選択 ---")
    for index, path in enumerate(available, start=1):
        print(f"  {index}: {path.name}")
    print("  例: 1,3 / すべて解析: all")

    while True:
        selection = input("\n番号を入力してください: ").strip()
        indices = parse_selection(selection, len(available))
        if indices:
            break
        print("  有効な番号を入力してください。")

    selected = [available[index] for index in indices]
    print(f"\n選択: {', '.join(path.name for path in selected)}")

    for tiff_path in selected:
        mask_path = find_mask_path(tiff_path)
        save_path = RESULTS_DIR / f"{tiff_path.stem}_result.png"
        blobs = run_pipeline(tiff_path=tiff_path, mask_path=mask_path, save_path=save_path)
        print(f"完了: {tiff_path.name}, 検出数={len(blobs)}")

    print("\nすべての解析が完了しました。")


if __name__ == "__main__":
    main()
