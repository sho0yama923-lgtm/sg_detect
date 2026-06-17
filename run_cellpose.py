import argparse
import os
import sys
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


SCRIPT_DIR = Path(__file__).resolve().parent
SAMPLES_DIR = SCRIPT_DIR / "SGsamples"
MASKS_DIR = SCRIPT_DIR / "SGmasks"
SHARED_CELLPOSE_ROOT = SCRIPT_DIR.parent / "shared-tools" / "cellpose"

MODEL_TYPE = "cyto2"
CELLPROB_THRESHOLD = -2.0
DIAMETER_ORIGINAL = 400
DOWNSAMPLE_FACTOR = 4


def add_shared_cellpose_src_to_path(root: Path = SHARED_CELLPOSE_ROOT) -> Path:
    src_dir = root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    return src_dir


add_shared_cellpose_src_to_path()

from shared_cellpose.cellpose_masks import (  # noqa: E402
    build_cellpose_model,
    collect_tiff_paths,
    load_tiff_2d,
    run_cellpose_single,
)
from tifffile import imwrite  # noqa: E402


def parse_selection(selection: str, count: int) -> list[int]:
    normalized = selection.strip().lower()
    if normalized == "all":
        return list(range(count))
    indices: list[int] = []
    for part in normalized.split(","):
        token = part.strip()
        if token.isdigit():
            index = int(token) - 1
            if 0 <= index < count:
                indices.append(index)
    return sorted(set(indices))


def select_files(all_paths: list[Path]) -> list[Path]:
    print("--- Select files to process ---")
    for index, path in enumerate(all_paths, start=1):
        print(f"  {index}: {path.name}")
    print("  Examples: 1,3 or all")

    while True:
        selection = input("\nSelection: ").strip()
        indices = parse_selection(selection, len(all_paths))
        if indices:
            return [all_paths[index] for index in indices]
        print("  Enter a valid selection.")


def run_batch(tiff_paths: list[Path], *, use_gpu: bool, cellpose_root: Path) -> None:
    add_shared_cellpose_src_to_path(cellpose_root)
    MASKS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\nSamples folder : {SAMPLES_DIR}")
    print(f"Masks folder   : {MASKS_DIR}")
    print(f"File count     : {len(tiff_paths)}")
    print()

    model = build_cellpose_model(use_gpu=use_gpu, model_type=MODEL_TYPE)
    succeeded = 0
    total_cells = 0
    skipped: list[str] = []

    for index, tiff_path in enumerate(tiff_paths, start=1):
        print(f"[{index}/{len(tiff_paths)}] {tiff_path.name}")

        try:
            image = load_tiff_2d(tiff_path, downsample_factor=DOWNSAMPLE_FACTOR)
            mask = run_cellpose_single(
                model,
                image,
                diameter=float(DIAMETER_ORIGINAL) / DOWNSAMPLE_FACTOR,
                channels=(0, 0),
                cellprob_threshold=CELLPROB_THRESHOLD,
            )
        except Exception as exc:
            print(f"  [SKIP] Cellpose failed: {exc}")
            skipped.append(tiff_path.name)
            continue

        cell_count = int(mask.max())
        output_path = MASKS_DIR / f"{tiff_path.stem}_mask.tif"
        imwrite(str(output_path), mask, compression="zlib")
        print(f"  cells={cell_count}")
        print(f"  saved={output_path}")

        succeeded += 1
        total_cells += cell_count

    print()
    print("=" * 50)
    print(f"Processed : {succeeded}/{len(tiff_paths)}")
    print(f"Total cells: {total_cells}")
    if skipped:
        print(f"Skipped   : {', '.join(skipped)}")
    print(f"Mask dir  : {MASKS_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Cellpose segmentation using the shared Cellpose tools."
    )
    parser.add_argument("--gpu", action="store_true", default=False, help="Use GPU if available.")
    parser.add_argument("--all", action="store_true", default=False, dest="process_all", help="Process all TIFF files.")
    parser.add_argument(
        "--cellpose-root",
        default=str(SHARED_CELLPOSE_ROOT),
        help="Path to the shared Cellpose tools root.",
    )
    args = parser.parse_args()

    all_paths = collect_tiff_paths(SAMPLES_DIR)
    if not all_paths:
        print(f"[ERROR] No TIFF files found in {SAMPLES_DIR}")
        sys.exit(1)

    selected = all_paths if args.process_all else select_files(all_paths)
    print(f"\nSelected: {', '.join(path.name for path in selected)}")
    run_batch(selected, use_gpu=args.gpu, cellpose_root=Path(args.cellpose_root))


if __name__ == "__main__":
    main()
