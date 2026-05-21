# ── model/prepare_dataset.py ─────────────────────────────────────────────────
"""
Split a flat class-subfolder dataset into train / val / test sets.

Usage:
    python model/prepare_dataset.py --src raw_data --dst dataset
    python model/prepare_dataset.py --src raw_data --dst dataset --split 0.7 0.15 0.15
"""
import argparse
import random
import shutil
from pathlib import Path


def split_class(
    class_dir: Path,
    dst: Path,
    ratios: tuple[float, float, float],
    seed: int = 42,
) -> None:
    images = sorted(class_dir.iterdir())
    random.seed(seed)
    random.shuffle(images)

    n = len(images)
    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])

    splits = {
        "train": images[:n_train],
        "val": images[n_train : n_train + n_val],
        "test": images[n_train + n_val :],
    }

    for split_name, files in splits.items():
        out_dir = dst / split_name / class_dir.name
        out_dir.mkdir(parents=True, exist_ok=True)
        for f in files:
            shutil.copy2(f, out_dir / f.name)

    print(
        f"  {class_dir.name}: {len(splits['train'])} train / "
        f"{len(splits['val'])} val / {len(splits['test'])} test"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare train/val/test dataset splits")
    parser.add_argument("--src", required=True, type=Path, help="Source directory with class subfolders")
    parser.add_argument("--dst", required=True, type=Path, help="Destination directory")
    parser.add_argument(
        "--split",
        nargs=3,
        type=float,
        default=[0.7, 0.15, 0.15],
        metavar=("TRAIN", "VAL", "TEST"),
    )
    args = parser.parse_args()

    ratios = tuple(args.split)
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {sum(ratios):.4f}")

    class_dirs = [d for d in sorted(args.src.iterdir()) if d.is_dir()]
    if not class_dirs:
        raise FileNotFoundError(f"No class subdirectories found in {args.src}")

    print(f"Splitting {len(class_dirs)} classes → {args.dst}")
    for class_dir in class_dirs:
        split_class(class_dir, args.dst, ratios)

    print("Done.")


if __name__ == "__main__":
    main()
