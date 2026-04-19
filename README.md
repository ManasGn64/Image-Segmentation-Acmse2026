# Grayscale Image Segmentation — ACMSE 2026

BFS flood-fill segmentation with intensity threshold ≤ 15, written in pure Python + NumPy.

## Quick Start

```bash
pip install numpy pillow

# Run on default contest_dataset/ structure:
python segment.py

# Or specify directories:
python segment.py segment contest_dataset/test/images predicted_masks/test
```

## Algorithm

BFS (Breadth-First Search) flood-fill. Each unvisited pixel seeds a new segment.
Neighbors are added to the segment if they are 4-directionally adjacent and
`|intensity(current) - intensity(neighbor)| <= 15`.

- Time: **O(H × W)** per image  
- Space: **O(H × W)**  
- No recursion (uses `collections.deque` — no stack overflow risk)

## Output

Predicted masks saved as **16-bit grayscale PNGs** where each pixel value = Segment ID.

## Files

| File | Purpose |
|------|---------|
| `segment.py` | Main algorithm + CLI |
| `utils/metrics.py` | ARI, pixel accuracy, constraint checker |
| `visualize.py` | Colorized side-by-side visualization |
| `REPORT.md` | Full 2-page technical report |
| `predicted_masks/test/` | **Submission: 50 predicted masks** |

## Verify Correctness

```python
from utils.metrics import check_constraints
result = check_constraints(image_array, labels)
# → {'unlabeled_pixels': 0, 'same_segment_threshold_violations': 0, 'passed': True}
```
