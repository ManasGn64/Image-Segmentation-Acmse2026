# Image Segmentation Report
## ACMSE 2026 Undergraduate Programming Contest

---

## Problem Summary

Given a grayscale image, assign every pixel a **Segment ID** such that two pixels
share a segment if and only if they are connected via a chain of 4-directionally
adjacent pixels where each consecutive pair has intensity difference ≤ 15.

---

## Algorithm: BFS Flood-Fill

### Why BFS?

The segmentation rule defines a **connected component** problem on a pixel grid.
BFS (Breadth-First Search) is the natural, provably correct solution:

- Iterates over every unvisited pixel as a potential seed.
- Explores neighbors using a FIFO queue, propagating the segment label only when
  the intensity constraint is satisfied.
- Each pixel is enqueued and dequeued exactly once → **O(H × W)** time complexity.

BFS was chosen over DFS to avoid Python's recursion limit on large images, and
over Union-Find because the constraint is applied edge-by-edge during traversal
(neighbor-to-current comparison), which maps directly onto BFS propagation.

---

## Implementation Details

### File Structure

```
segment.py          # Main script — core algorithm + CLI
utils/
  metrics.py        # Evaluation (ARI, pixel accuracy, constraint checker)
visualize.py        # Optional: side-by-side colorized visualization
contest_dataset/    # Input data (train/test images and train masks)
predicted_masks/    # Output masks (test set for submission)
```

### Core Function: `segment_image(image_array)`

```
For every pixel (r, c) in raster order:
    If already labeled → skip
    Else:
        Assign new segment_id
        BFS from (r, c):
            For each neighbor (nr, nc) in {up, down, left, right}:
                If unlabeled AND |I[r,c] - I[nr,nc]| ≤ 15:
                    Label (nr, nc) with current segment_id
                    Enqueue (nr, nc)
        Increment segment_id
```

**Key design choice:** The intensity check compares each neighbor to its **direct
parent in the BFS tree** (the pixel being expanded), not to the original seed.
This ensures that slowly-varying gradients can span a single segment, which is
consistent with the problem's pairwise adjacency definition.

### Output Format

Masks are saved as **16-bit grayscale PNGs** (`uint16`), which supports up to
65,535 unique segment IDs — sufficient for all contest images. The pixel value
directly encodes the Segment ID. Images are read back with `PIL.Image.open()`
and cast to `int32` for arithmetic operations.

---

## Complexity Analysis

| Operation       | Complexity          |
|-----------------|---------------------|
| Time (per image)| O(H × W)            |
| Space           | O(H × W)            |
| Queue ops       | Each pixel enqueued and dequeued exactly once |

Empirical benchmarks on random images:

| Image Size | Time     | Segments (random) |
|------------|----------|-------------------|
| 64×64      | ~0.006 s | ~3,178            |
| 128×128    | ~0.049 s | ~12,630           |
| 256×256    | ~0.102 s | ~50,256           |
| 512×512    | ~0.424 s | ~201,070          |

For the 50 test images, total expected runtime is well under 60 seconds.

---

## Correctness Verification

A constraint checker (`utils/metrics.check_constraints`) validates:

1. **No unlabeled pixels** — every pixel has a segment ID ≠ -1.
2. **No threshold violations** — for every pair of same-segment adjacent pixels,
   `|I(P1) - I(P2)| ≤ 15`.

All synthetic test cases pass with zero violations:
- Uniform image → 1 segment ✓
- Checkerboard (0/200) → 16 isolated segments ✓
- Linear gradient → 1 segment (all diffs = 1) ✓
- Multi-region image → correct 4-region split ✓

---

## Allowed Libraries Used

- `numpy` — array operations, pixel access
- `PIL / Pillow` — image I/O
- `collections.deque` — BFS queue (standard library)

No external AI APIs or pre-built segmentation functions were used.

---

## How to Run

```bash
# Segment the test set (default mode):
python segment.py

# Segment a specific directory:
python segment.py segment contest_dataset/test/images predicted_masks/test

# Evaluate predictions against ground truth:
python segment.py evaluate predicted_masks/train contest_dataset/train/masks

# Visualize a result (side-by-side):
python visualize.py contest_dataset/train/images/1.png predicted_masks/train/1.png out.png
```
