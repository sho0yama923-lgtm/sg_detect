# -*- coding: utf-8 -*-
"""
細胞内顆粒（輝点）検出スクリプト
- White Top-Hat変換で輝度むらを補正
- LoG（Laplacian of Gaussian）ブロブ検出で顆粒を検出
- 直線配列フィルタで線状構造上の誤検出を除外
"""

import os
import numpy as np
import tifffile
import matplotlib
matplotlib.rcParams['font.family'] = 'Meiryo'
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from skimage import exposure, filters, morphology
from skimage.feature import blob_log
from skimage.transform import downscale_local_mean
from skimage.util import img_as_float


# ─────────────────────────────────────────────
# 1. TIFFファイル読み込み
# ─────────────────────────────────────────────

def load_tiff(path: str, downsample_factor: int = 4) -> np.ndarray:
    """TIFFを読み込み、2Dグレースケール画像を返す。
    downsample_factor: 縮小倍率（1=縮小なし、4=1/4解像度）
    """
    img = tifffile.imread(path)
    print(f"読み込み完了: shape={img.shape}, dtype={img.dtype}")
    while img.ndim > 2:
        img = img[0]
        print(f"  → 先頭スライス/チャンネルを選択: shape={img.shape}")
    if downsample_factor > 1:
        img = downscale_local_mean(img, (downsample_factor, downsample_factor)).astype(img.dtype)
        print(f"  → ダウンサンプリング (1/{downsample_factor}): shape={img.shape}")
    return img

# ─────────────────────────────────────────────
# 2. 輝度むら補正（White Top-Hat変換）
# ─────────────────────────────────────────────

def correct_uneven_illumination(img: np.ndarray, disk_radius: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """
    White Top-Hat変換による輝度むら補正。
    戻り値: (補正後画像, 推定された背景画像)
    """
    img_f = img_as_float(img)
    selem = morphology.disk(disk_radius)
    opened = morphology.opening(img_f, selem)  # これが顆粒を消した「背景画像」
    top_hat = np.clip(img_f - opened, 0, None)
    print(f"輝度むら補正完了 (disk_radius={disk_radius}px)")
    return top_hat, opened


# ─────────────────────────────────────────────
# 3. ノイズ除去
# ─────────────────────────────────────────────

def denoise(img: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    return filters.gaussian(img, sigma=sigma)


# ─────────────────────────────────────────────
# 4. 顆粒検出：LoGブロブ検出
# ─────────────────────────────────────────────

def detect_granules_log(
    img: np.ndarray,
    min_sigma: float = 1.5,
    max_sigma: float = 10.0,
    num_sigma: int = 15,
    threshold: float | None = None,
    threshold_rel: float = 0.15,
    overlap: float = 0.5,
) -> np.ndarray:
    """
    LoGブロブ検出。
    min_sigma / max_sigma: 検出する顆粒の最小・最大スケール（px単位の半径 ≈ sigma * √2）。
                           大きな顆粒が複数検出される場合は max_sigma を上げる。
    threshold_rel: LoG応答の最大値に対する相対閾値。
                   大きいほど検出数が減り、明確な輝点のみ残る（デフォルト 0.15）。
    戻り値: ndarray shape (N, 3) = [y, x, radius_px]
    """
    blobs = blob_log(
        img,
        min_sigma=min_sigma,
        max_sigma=max_sigma,
        num_sigma=num_sigma,
        threshold=threshold,
        threshold_rel=threshold_rel,
        overlap=overlap,
    )
    if blobs.size > 0:
        blobs[:, 2] = blobs[:, 2] * np.sqrt(2)  # sigma → 半径に変換
    return blobs


# ─────────────────────────────────────────────
# 5. 直線配列フィルタ
# ─────────────────────────────────────────────

def filter_collinear_blobs(
    blobs: np.ndarray,
    max_distance: float = 60.0,
    angle_tolerance_deg: float = 25.0,
) -> np.ndarray:
    """
    両側に近傍blobがほぼ一直線に並んでいるblobを除外する。

    原理:
        各blob iに対し、半径 max_distance 内の隣接blobを探索する。
        隣接blobの中に「i を挟んで反対方向（角度差 ≒ 180°）にある2点 j, k」
        が存在する場合、blob i は線状構造の上にあるとみなして除外する。

    Parameters
    ----------
    max_distance       : 隣接blobとみなす最大距離 [px]
    angle_tolerance_deg: 「直線状」と判定する角度の許容幅 [度]
                         25 → 角度差が 155°〜180° なら直線とみなす
    """
    if len(blobs) < 3:
        return blobs

    pos = blobs[:, :2]  # [y, x] の座標
    N = len(pos)
    is_linear = np.zeros(N, dtype=bool)

    # cos(180° - tolerance) = cos(155°) を閾値とする
    # 内積が tol_cos 以下 ↔ 角度が (180°-tolerance) 以上 ↔ ほぼ逆方向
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
                # j と k が i を挟んで逆方向にある → 直線上
                if cos_angle < tol_cos:
                    flagged = True
                    break

        is_linear[i] = flagged

    kept = blobs[~is_linear]
    removed = is_linear.sum()
    print(f"直線配列フィルタ: {removed} 個除外 → {len(kept)} 個残存")
    return kept


# ─────────────────────────────────────────────
# 6. 可視化
# ─────────────────────────────────────────────

def visualize(
    img_raw: np.ndarray,
    img_corrected: np.ndarray,
    blobs: np.ndarray,
    save_path: str | None = None,
):
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    axes[0].imshow(img_raw, cmap="gray", interpolation="nearest")
    axes[0].set_title("元画像（輝度むら補正前）")
    axes[0].axis("off")

    axes[1].imshow(img_corrected, cmap="gray", interpolation="nearest")
    axes[1].set_title("White Top-Hat補正後")
    axes[1].axis("off")

    disp = exposure.rescale_intensity(img_raw.astype(float), out_range=(0, 1))
    disp_rgb = np.stack([disp] * 3, axis=-1)
    axes[2].imshow(disp_rgb, interpolation="nearest")
    for blob in blobs:
        y, x, r = blob
        axes[2].add_patch(
            mpatches.Circle((x, y), r, linewidth=1.0, edgecolor="lime", facecolor="none")
        )
    axes[2].set_title(f"検出顆粒: {len(blobs)} 個（緑円）")
    axes[2].axis("off")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"結果画像を保存しました: {save_path}")
    else:
        plt.show()


# ─────────────────────────────────────────────
# 6b. 局所コントラストフィルタ (置き換え部分)
# ─────────────────────────────────────────────

def filter_by_local_contrast(
    blobs: np.ndarray,
    img_tophat: np.ndarray,
    img_raw: np.ndarray,
    min_contrast: float = 0.08,  # 背景に対して何%明るいか (デフォルト: 8%以上)
    min_absolute: float = 0.003, # 絶対的な最低輝度 (極端な暗部ノイズを除外)
) -> np.ndarray:
    """
    検出されたblobが、元の細胞の局所的な明るさに対して十分なコントラスト
    (Weber contrast) を持っているかでフィルタリングする。
    明るい細胞内のわずかなテクスチャ(nosg)を除外しつつ、暗い細胞内の真の輝点(d)を残す。
    """
    if blobs.size == 0:
        return blobs

    H, W = img_tophat.shape
    # コントラスト計算のために元画像を0.0〜1.0のスケールに合わせる
    img_raw_f = img_as_float(img_raw)
    
    keep = []
    for blob in blobs:
        yi = int(np.clip(round(blob[0]), 0, H - 1))
        xi = int(np.clip(round(blob[1]), 0, W - 1))
        
        tophat_val = img_tophat[yi, xi]
        raw_val = img_raw_f[yi, xi]
        
        # 背景の明るさを推定 (元画像 - TopHat成分)
        bg_val = max(0.0, raw_val - tophat_val)
        
        # 条件1: 最低限の絶対強度を持っていること (カメラノイズ等を除外)
        # 条件2: 局所的な背景に対して指定した割合(min_contrast)以上の際立ちがあること
        if tophat_val >= min_absolute and tophat_val >= bg_val * min_contrast:
            keep.append(blob)

    result = np.array(keep) if keep else np.zeros((0, 3))
    removed = len(blobs) - len(result)
    print(f"局所コントラストフィルタ (contrast>={min_contrast}, abs>={min_absolute}): {removed} 個除外 → {len(result)} 個残存")
    return result

# ─────────────────────────────────────────────
# 6c. 背景エッジフィルタ (修正版)
# ─────────────────────────────────────────────

def filter_by_background_edge(
    blobs: np.ndarray,
    img_opened: np.ndarray,
    edge_threshold_rel: float = 0.2, 
) -> np.ndarray:
    """
    細胞核の縁や細胞の輪郭など、背景の急激な輝度変化（エッジ）に
    起因するアーティファクト（誤検出）を除外する。
    """
    if blobs.size == 0:
        return blobs
        
    # 顆粒が取り除かれた背景画像からエッジ（勾配）の強さを抽出
    bg_edges = filters.sobel(img_opened)
    
    max_edge = np.max(bg_edges)
    
    # 修正: 0.01の下限を撤廃し、純粋に最大エッジ強度の相対値(%)で判定。
    # （完全に真っ黒な画像でのエラーを防ぐためだけにごく微小な 1e-6 を設定）
    threshold = max(max_edge * edge_threshold_rel, 1e-6)
    
    H, W = img_opened.shape
    keep = []
    for blob in blobs:
        yi = int(np.clip(round(blob[0]), 0, H - 1))
        xi = int(np.clip(round(blob[1]), 0, W - 1))
        
        # 背景のエッジが閾値より「弱い」場所のblobだけ残す
        if bg_edges[yi, xi] < threshold:
            keep.append(blob)

    result = np.array(keep) if keep else np.zeros((0, 3))
    removed = len(blobs) - len(result)
    
    # デバッグ用にmax_edgeの値も出力するように変更
    print(f"背景エッジフィルタ (max_edge={max_edge:.4f}, 閾値={threshold:.4f}): {removed} 個除外 → {len(result)} 個残存")
    return result

# ─────────────────────────────────────────────
# 7. メインパイプライン (修正部分)
# ─────────────────────────────────────────────

def run_pipeline(
    tiff_path: str,
    downsample_factor: int = 2,
    disk_radius: int = 30,
    denoise_sigma: float = 1.0,
    min_sigma: float = 1.5,
    max_sigma: float = 10.0,
    threshold_rel: float = 0.15,
    min_contrast: float = 0.75,       # ← 前回調整した値に更新
    min_absolute: float = 0.003,
    edge_threshold_rel: float = 0.05, # ← 新規パラメータ
    max_distance: float = 60.0,
    angle_tolerance_deg: float = 25.0,
    save_path: str | None = None,
):
    # ダウンサンプリングに合わせてパラメータを自動スケール
    f = max(1, downsample_factor)
    disk_radius_s   = max(5,   disk_radius // f)
    min_sigma_s     = max(1.0, min_sigma   / f)
    max_sigma_s     = max(2.0, max_sigma   / f)
    max_distance_s  = max(5.0, max_distance / f)

    img_raw = load_tiff(tiff_path, downsample_factor=f)
    
    # 修正: img_opened（背景画像）も受け取る
    img_corrected, img_opened = correct_uneven_illumination(img_raw, disk_radius=disk_radius_s)
    
    img_denoised = denoise(img_corrected, sigma=denoise_sigma)

    blobs_all = detect_granules_log(
        img_denoised,
        min_sigma=min_sigma_s,
        max_sigma=max_sigma_s,
        threshold_rel=threshold_rel,
    )
    print(f"LoG検出数: {len(blobs_all)}")

    # 局所コントラストフィルタ
    blobs = filter_by_local_contrast(
        blobs_all, 
        img_tophat=img_denoised, 
        img_raw=img_raw, 
        min_contrast=min_contrast, 
        min_absolute=min_absolute
    )
    
    # 新規追加: 背景エッジフィルタ
    blobs = filter_by_background_edge(
        blobs,
        img_opened=img_opened,
        edge_threshold_rel=edge_threshold_rel
    )

    # 直線配列フィルタ
    blobs = filter_collinear_blobs(
        blobs,
        max_distance=max_distance_s,
        angle_tolerance_deg=angle_tolerance_deg,
    )

    visualize(img_raw, img_corrected, blobs, save_path=save_path)
    return blobs

# ─────────────────────────────────────────────
# 8. 対話式入力
# ─────────────────────────────────────────────

# 入力フォルダと結果保存フォルダ
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
SAMPLES_DIR = os.path.join(SCRIPT_DIR, "SGsamples")
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")

def parse_selection(sel: str, n: int) -> list[int]:
    """番号入力をパースして0始まりインデックスのリストを返す。
    例: "1,3,5" → [0,2,4] / "all" → [0,1,...,n-1]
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


if __name__ == "__main__":
    print("=== 細胞内顆粒検出ツール ===")
    print(f"サンプルフォルダ: {SAMPLES_DIR}")
    print(f"結果保存フォルダ: {RESULTS_DIR}")

    os.makedirs(RESULTS_DIR, exist_ok=True)

    tiff_files = sorted([
        f for f in os.listdir(SAMPLES_DIR)
        if f.lower().endswith((".tif", ".tiff"))
    ])

    if not tiff_files:
        print(f"\nエラー: {SAMPLES_DIR} にTIFFファイルが見つかりません。")
        raise SystemExit(1)

    print("\n--- 解析するファイルを選んでください ---")
    for i, name in enumerate(tiff_files, start=1):
        print(f"  {i}: {name}")
    print(f"  （複数選択: カンマ区切り例 '1,3,5' / 全選択: 'all'）")

    while True:
        sel = input(f"\n番号を入力してください: ").strip()
        indices = parse_selection(sel, len(tiff_files))
        if indices:
            break
        print("  正しい番号を入力してください。")

    selected_files = [tiff_files[i] for i in indices]
    print(f"\n選択: {', '.join(selected_files)}")

    for name in selected_files:
        tiff_path = os.path.join(SAMPLES_DIR, name)
        stem = os.path.splitext(name)[0]
        save_path = os.path.join(RESULTS_DIR, f"{stem}_result.png")

        print(f"\n{'='*40}")
        print(f"解析中: {name}")
        print(f"{'='*40}")
        blobs = run_pipeline(tiff_path, save_path=save_path)
        print(f"→ 完了: {len(blobs)} 個の顆粒を検出")
        print(f"   結果画像: {save_path}")

    print(f"\n=== すべての解析が完了しました ===")
