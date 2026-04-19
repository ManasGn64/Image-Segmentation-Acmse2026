"""
AI Image Segmentation - ACMSE 2026 Programming Contest
=======================================================
Algorithm: BFS-based flood fill with intensity threshold
Rule: Two adjacent pixels (4-directional) belong to the same segment
      if |I(P1) - I(P2)| <= THRESHOLD (default 15)

Author: Manas Gnawali Ayush Acaharya Rajan Pandey
"""

import numpy as np
from PIL import Image
from collections import deque
import os
import sys
import time


# ── Configuration ──────────────────────────────────────────────────────────────
THRESHOLD = 15          # Maximum allowed intensity difference between neighbors
DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]   # Up, Down, Left, Right (4-directional)


# ── Core Algorithm ─────────────────────────────────────────────────────────────
def segment_image(image_array: np.ndarray) -> np.ndarray:
    """
    Segment a grayscale image using BFS flood-fill.

    Each pixel is assigned a unique Segment ID. Two pixels share a segment
    if they are 4-directionally adjacent and their intensity difference is <= THRESHOLD.

    Parameters
    ----------
    image_array : np.ndarray
        2D array of dtype uint8, shape (H, W), pixel values in [0, 255].

    Returns
    -------
    np.ndarray
        2D array of dtype int32, shape (H, W), where each value is a Segment ID
        starting from 0. Every pixel belongs to exactly one segment.
    """
    H, W = image_array.shape
    labels = np.full((H, W), -1, dtype=np.int32)
    segment_id = 0

    for start_r in range(H):
        for start_c in range(W):
            # Skip already-labeled pixels
            if labels[start_r, start_c] != -1:
                continue

            # BFS from this seed pixel
            queue = deque()
            queue.append((start_r, start_c))
            labels[start_r, start_c] = segment_id
            seed_intensity = int(image_array[start_r, start_c])

            while queue:
                r, c = queue.popleft()
                current_intensity = int(image_array[r, c])

                for dr, dc in DIRS:
                    nr, nc = r + dr, c + dc
                    # Bounds check
                    if nr < 0 or nr >= H or nc < 0 or nc >= W:
                        continue
                    # Already labeled
                    if labels[nr, nc] != -1:
                        continue
                    neighbor_intensity = int(image_array[nr, nc])
                    # Check direct edge constraint: (r,c) <-> (nr,nc)
                    if abs(neighbor_intensity - current_intensity) > THRESHOLD:
                        continue
                    # Before labeling, verify that (nr,nc) is compatible with ALL
                    # already-labeled same-segment neighbors. This prevents a subtle
                    # violation where two pixels reach the segment via different BFS
                    # paths but are directly adjacent to each other with diff > threshold.
                    compatible = True
                    for dr2, dc2 in DIRS:
                        nnr, nnc = nr + dr2, nc + dc2
                        if 0 <= nnr < H and 0 <= nnc < W:
                            if labels[nnr, nnc] == segment_id:
                                if abs(neighbor_intensity - int(image_array[nnr, nnc])) > THRESHOLD:
                                    compatible = False
                                    break
                    if compatible:
                        labels[nr, nc] = segment_id
                        queue.append((nr, nc))

            segment_id += 1

    return labels


def process_image(input_path: str, output_path: str) -> dict:
    """
    Load a grayscale image, segment it, and save the mask.

    Parameters
    ----------
    input_path  : str  Path to the input PNG image.
    output_path : str  Path where the output mask PNG will be saved.

    Returns
    -------
    dict  Info about the processed image (filename, num_segments, time_sec).
    """
    t0 = time.perf_counter()

    # Load image as grayscale
    img = Image.open(input_path).convert("L")
    arr = np.array(img, dtype=np.uint8)

    # Run segmentation
    labels = segment_image(arr)

    # Save mask as 16-bit PNG (supports up to 65535 unique segment IDs).
    # 16-bit is the safest cross-platform format readable by numpy/PIL.
    num_segments = labels.max() + 1
    if num_segments <= 65535:
        mask_img = Image.fromarray(labels.astype(np.uint16))
    else:
        # Extremely fragmented image: fall back to 32-bit mode
        mask_img = Image.fromarray(labels.astype(np.int32), mode="I")
    mask_img.save(output_path)

    elapsed = time.perf_counter() - t0
    fname = os.path.basename(input_path)
    print(f"  [{fname}]  segments={num_segments:>6}  time={elapsed:.3f}s")

    return {"filename": fname, "num_segments": num_segments, "time_sec": round(elapsed, 4)}


def run_directory(input_dir: str, output_dir: str) -> list:
    """
    Process all PNG images in input_dir and write masks to output_dir.

    Parameters
    ----------
    input_dir  : str  Folder containing input grayscale PNGs.
    output_dir : str  Folder where output masks will be saved.

    Returns
    -------
    list  Summary records for each processed image.
    """
    os.makedirs(output_dir, exist_ok=True)
    png_files = sorted(
        [f for f in os.listdir(input_dir) if f.lower().endswith(".png")]
    )

    if not png_files:
        print(f"No PNG files found in {input_dir}")
        return []

    print(f"\nProcessing {len(png_files)} images from '{input_dir}'")
    print(f"Output → '{output_dir}'\n")

    results = []
    for fname in png_files:
        in_path = os.path.join(input_dir, fname)
        out_path = os.path.join(output_dir, fname)
        info = process_image(in_path, out_path)
        results.append(info)

    return results


# ── Evaluation Helper ──────────────────────────────────────────────────────────
def evaluate(pred_dir: str, gt_dir: str) -> dict:
    """
    Evaluate predicted masks against ground-truth masks using Pixel Accuracy
    and Adjusted Rand Index (ARI).

    Note: Segment IDs don't need to match; we compare adjacency structure.

    Parameters
    ----------
    pred_dir : str  Folder with predicted mask PNGs.
    gt_dir   : str  Folder with ground-truth mask PNGs.

    Returns
    -------
    dict  Per-image and aggregate metrics.
    """
    from utils.metrics import pixel_accuracy, adjusted_rand_index

    pred_files = sorted([f for f in os.listdir(pred_dir) if f.endswith(".png")])
    records = []

    for fname in pred_files:
        pred_path = os.path.join(pred_dir, fname)
        gt_path   = os.path.join(gt_dir, fname)
        if not os.path.exists(gt_path):
            continue

        pred = np.array(Image.open(pred_path)).astype(np.int32)
        gt   = np.array(Image.open(gt_path)).astype(np.int32)

        acc = pixel_accuracy(pred, gt)
        ari = adjusted_rand_index(pred.ravel(), gt.ravel())
        records.append({"filename": fname, "pixel_accuracy": acc, "ari": ari})
        print(f"  {fname}  acc={acc:.4f}  ARI={ari:.4f}")

    if records:
        avg_acc = np.mean([r["pixel_accuracy"] for r in records])
        avg_ari = np.mean([r["ari"] for r in records])
        print(f"\n  Average  acc={avg_acc:.4f}  ARI={avg_ari:.4f}")

    return {"records": records}


# ── CLI Entry Point ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Grayscale image segmentation via BFS flood-fill (threshold=15)"
    )
    subparsers = parser.add_subparsers(dest="command")

    # ── segment command ──
    seg_parser = subparsers.add_parser("segment", help="Segment images in a directory")
    seg_parser.add_argument("input_dir",  help="Input directory with PNG images")
    seg_parser.add_argument("output_dir", help="Output directory for mask PNGs")

    # ── evaluate command ──
    eval_parser = subparsers.add_parser("evaluate", help="Evaluate predictions vs ground truth")
    eval_parser.add_argument("pred_dir", help="Directory with predicted masks")
    eval_parser.add_argument("gt_dir",   help="Directory with ground-truth masks")

    # ── Default: run both train and test ──
    args = parser.parse_args()

    if args.command == "segment":
        results = run_directory(args.input_dir, args.output_dir)
        total_time = sum(r["time_sec"] for r in results)
        print(f"\nDone. {len(results)} images processed in {total_time:.2f}s total.")

    elif args.command == "evaluate":
        evaluate(args.pred_dir, args.gt_dir)

    else:
        # Default: process train + test sets
        print("=== Running segmentation on train set ===")
        run_directory("contest_dataset/train/images", "predicted_masks/train")

        print("\n=== Running segmentation on test set ===")
        run_directory("contest_dataset/test/images", "predicted_masks/test")

        print("\nAll done! Test masks saved to predicted_masks/test/")
