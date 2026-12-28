# Cross-camera player re-identification

Track football players in two unsynchronised camera views (`broadcast.mp4` and
`tacticam.mp4`) and match the tracks one-to-one across views. The project keeps
the original colour baseline and measures it honestly against an HSV histogram,
a DINOv2 embedding and a global assignment rule.

## Pipeline

```
broadcast.mp4 ──► YOLOv8 + ByteTrack ──► tracks ──► torso/box crops ──► features ─┐
                                                                                  ├─► cost matrix ─► one-to-one assignment ─► matches + rendered video
tacticam.mp4  ──► YOLOv8 + ByteTrack ──► tracks ──► torso/box crops ──► features ─┘        (team gate, max_cost)
                                                     └─► joint team clustering (k-means over both views, k=3)
```

Matching works on tracks, not frames, so the two clips do not need to be
synchronised. The detector, tracker, features and team labels are cached in
`outputs/`; caches are reused only when their full settings key matches.

## Data

The two input clips show third-party broadcast footage. They were provided with
permission for this project and are **not** covered by the MIT licence; see
[DATA_NOTICE.md](DATA_NOTICE.md). The original `player_ball.pt` weights are not
in the repository and are unavailable; the pipeline uses pretrained COCO YOLOv8
person detection (`yolov8s.pt`, downloaded automatically). Ball detection is out
of scope. Cross-view accuracy has no ground truth; see
[docs/LABELLING.md](docs/LABELLING.md).

## Features and the crop each one uses

| Feature | Crop | Notes |
| --- | --- | --- |
| `meanbgr` | **whole person box** | The original method: mean BGR colour of the whole box, kept as the baseline. |
| `hsvhist` | **torso crop** | Joint 8×4×4 HSV histogram of the upper-body region (rows 10–55 %, columns 18–82 % of the box). |
| `dino` | **torso crop** | DINOv2 ViT-S/14 (`vit_small_patch14_dinov2.lvd142m`) through timm on CPU, 84 px input. |
| Team colours | **torso crop** | Median HSV summary per track, then one joint k-means over both views. |

Track-level features are the median over the track's frames, L2-normalised.
Cache keys: detection cache = weights, conf, imgsz, tracker, device, classes,
min box height, min aspect, min grass fraction; feature cache = min_frames,
use_dino, crop settings (torso rows/cols, which crop each feature uses), HSV bins,
DINO model and input size, device. A mismatch recomputes. Use `--force` to
recompute anyway.

## Detection and tracking

<!-- BEGIN:detection-stats -->
| View | Frames | Frames with detections | Detections | Detections / frame (max) | Box height median (px) | Tracks | Tracks ≥ 8 frames | Track length (min / median / max) | Team cluster sizes | Silhouette |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| broadcast | 132 | 125 | 1240 | 9.39 (13) | 99 | 39 | 22 | 1 / 10.0 / 120 | 10 / 9 / 20 | 0.63 |
| tacticam | 201 | 201 | 4879 | 24.27 (30) | 49 | 86 | 61 | 1 / 23.5 / 201 | 26 / 17 / 43 | 0.58 |

Team clustering: joint k-means over both views; joint silhouette = 0.59. Cluster ids are shared by both views.
<!-- END:detection-stats -->

## Team clustering and gating

Team descriptors (torso HSV medians) from both views are clustered in **one
joint k-means** (k=3), so cluster id `0` in broadcast is the same kit group as
cluster id `0` in tacticam. `teams.json` stores that single label space.
Contact sheets per cluster from both views (written to
`outputs/cluster_sheet_<k>.jpg`; a small labelsheet sample is in
`docs/assets/labelsheet_sample.jpg`) showed mixed agreement: cluster 0 is red Liverpool in both views and cluster 1
is cyan/dark staff and goalkeepers in both views, but cluster 2 is white Real
Madrid players in broadcast while in tacticam it mixes white players with
yellow-green staff and dark tracks. Because the kit colours cannot be aligned
confidently for every cluster, **team gating is off by default**
(`--team-gate off`). Pass `--team-gate on` to use the joint labels; the label
space itself is shared in either case.

## Cost threshold derived from E1

<!-- BEGIN:threshold -->
Derived default `max_cost` = **0.130** (derived from E1 split-track distances; feature `dino`, 95th percentile of the early-vs-late cosine distance of the same track, 83 eligible tracks in both views). Per view: broadcast: 0.077 median / 0.162 p95 over 22 tracks, tacticam: 0.045 median / 0.093 p95 over 61 tracks.
<!-- END:threshold -->

The default `max_cost` is not hand-picked: it is the 95th percentile of the
early-vs-late cosine distance of the same track in E1 (both views, chosen
feature). Override with `--max-cost`.

Costs above the threshold stay unmatched, so a low threshold leaves more tracks
unmatched (see the sensitivity table).

## Sensitivity to `max_cost`

<!-- BEGIN:sensitivity -->
| max_cost | Matched pairs | Unmatched query | Unmatched gallery | Mean similarity of matched pairs |
| --- | --- | --- | --- | --- |
| 0.10 | 13 | 48 | 9 | 0.921 |
| 0.13 **(default)** | 18 | 43 | 4 | 0.913 |
| 0.15 | 19 | 42 | 3 | 0.908 |
| 0.20 | 22 | 39 | 0 | 0.896 |
| 0.25 | 22 | 39 | 0 | 0.896 |
| 0.30 | 22 | 39 | 0 | 0.896 |
| 0.35 | 22 | 39 | 0 | 0.896 |
| 0.40 | 22 | 39 | 0 | 0.896 |
| 0.50 | 22 | 39 | 0 | 0.896 |
<!-- END:sensitivity -->

## E1: split-track proxy

Each eligible track is split into early and late halves. The early-half feature
queries the late-half features of all tracks in the same view. Precision@1,
precision@5 and MRR use 1000 seeded bootstrap resamples over tracks; the random
baseline is 1/N.

<!-- BEGIN:e1 -->
| View | Feature | Team gating | Tracks | Precision@1 | Precision@1 95% CI | Precision@5 | MRR | Random P@1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| broadcast | dino | ungated | 22 | 0.636 | [0.409, 0.818] | 0.955 | 0.739 | 0.045 |
| broadcast | dino | gated | 22 | 0.636 | [0.409, 0.818] | 0.955 | 0.749 | 0.045 |
| broadcast | hsvhist | ungated | 22 | 0.500 | [0.273, 0.727] | 0.909 | 0.645 | 0.045 |
| broadcast | hsvhist | gated | 22 | 0.500 | [0.273, 0.727] | 0.909 | 0.666 | 0.045 |
| broadcast | meanbgr | ungated | 22 | 0.455 | [0.273, 0.637] | 0.864 | 0.616 | 0.045 |
| broadcast | meanbgr | gated | 22 | 0.455 | [0.273, 0.637] | 0.864 | 0.620 | 0.045 |
| tacticam | dino | ungated | 61 | 0.574 | [0.459, 0.689] | 0.885 | 0.708 | 0.016 |
| tacticam | dino | gated | 61 | 0.574 | [0.459, 0.689] | 0.885 | 0.710 | 0.016 |
| tacticam | hsvhist | ungated | 61 | 0.557 | [0.442, 0.689] | 0.820 | 0.676 | 0.016 |
| tacticam | hsvhist | gated | 61 | 0.574 | [0.459, 0.705] | 0.820 | 0.684 | 0.016 |
| tacticam | meanbgr | ungated | 61 | 0.361 | [0.246, 0.492] | 0.754 | 0.532 | 0.016 |
| tacticam | meanbgr | gated | 61 | 0.410 | [0.279, 0.541] | 0.803 | 0.578 | 0.016 |
<!-- END:e1 -->

## E2: synthetic cross-view perturbation proxy

Each track's representative crop is perturbed (downscale to 50 % and back,
blur, brightness/colour jitter, small perspective warp, seeded) and matched
against itself. Same metrics as E1.

<!-- BEGIN:e2 -->
| View | Feature | Team gating | Tracks | Precision@1 | Precision@1 95% CI | Precision@5 | MRR | Random P@1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| broadcast | dino | ungated | 21 | 0.857 | [0.714, 1.000] | 1.000 | 0.909 | 0.048 |
| broadcast | dino | gated | 21 | 0.905 | [0.762, 1.000] | 1.000 | 0.944 | 0.048 |
| broadcast | hsvhist | ungated | 21 | 0.381 | [0.190, 0.619] | 0.810 | 0.570 | 0.048 |
| broadcast | hsvhist | gated | 21 | 0.429 | [0.238, 0.667] | 0.857 | 0.614 | 0.048 |
| broadcast | meanbgr | ungated | 21 | 0.286 | [0.095, 0.476] | 1.000 | 0.551 | 0.048 |
| broadcast | meanbgr | gated | 21 | 0.286 | [0.095, 0.476] | 1.000 | 0.551 | 0.048 |
| tacticam | dino | ungated | 51 | 0.529 | [0.392, 0.667] | 0.824 | 0.666 | 0.020 |
| tacticam | dino | gated | 51 | 0.569 | [0.451, 0.706] | 0.882 | 0.709 | 0.020 |
| tacticam | hsvhist | ungated | 51 | 0.314 | [0.196, 0.431] | 0.725 | 0.474 | 0.020 |
| tacticam | hsvhist | gated | 51 | 0.333 | [0.216, 0.451] | 0.725 | 0.492 | 0.020 |
| tacticam | meanbgr | ungated | 51 | 0.078 | [0.020, 0.157] | 0.471 | 0.286 | 0.020 |
| tacticam | meanbgr | gated | 51 | 0.157 | [0.078, 0.255] | 0.627 | 0.371 | 0.020 |
<!-- END:e2 -->

## E3: real cross-view accuracy

<!-- BEGIN:cross-view-status -->
**Cross-view accuracy: not measured (no ground truth); see [docs/LABELLING.md](docs/LABELLING.md).**
<!-- END:cross-view-status -->

## Old greedy vs new one-to-one assignment

The original matcher took a per-query argmax, so several queries could share one
partner. The new matcher solves one global assignment with
`scipy.optimize.linear_sum_assignment`, using a large finite penalty for
forbidden/over-threshold pairs and then dropping them.

<!-- BEGIN:matching -->
| Method | Pairs | Distinct partners | Pairs sharing a partner | Unmatched query | Unmatched gallery | Similarity (mean / min) | Median winner margin |
| --- | --- | --- | --- | --- | --- | --- | --- |
| New: one-to-one `linear_sum_assignment` | 18 | 18 | 0 | 43 | 4 | 0.913 / 0.878 | 0.0080 |
| Old: greedy per-query argmax | 61 | 12 | 49 | 0 | — | — | — |

Feature: `dino`; team gate: `off`; max_cost: 0.130; one-to-one rate: yes.
<!-- END:matching -->

## What is not measured, and limitations

- **Real cross-view accuracy is not measured**: there is no ground truth for
  the two clips. E1 and E2 are proxies inside one view / on synthetic changes.
- Small players (median box height about 49 px in tacticam; torso crops about
  34×44 px in broadcast) carry little appearance detail.
- Same-kit teammates are nearly indistinguishable by colour or even embeddings.
- There is no pitch homography or spatio-temporal alignment; the clips are
  short (132 and 201 frames) and not synchronised.
- Everything ran on CPU; this is a small prototype, not a benchmark.
- A few off-pitch people (stewards, camera operators, bench players) pass the
  grass-below-feet filter and stay in the track pool.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
# ultralytics pulls opencv-python; on a headless machine switch to headless:
pip uninstall -y opencv-python && pip install opencv-python-headless==5.1.0.95
pip install -e .

python -m crossview run-all --out outputs/   # or --root .
python scripts/update_readme_tables.py
```

Commands: `detect`, `teams`, `features`, `match`, `eval`, `render`,
`labelsheet`, `run-all`. All take `--root`, `--seed` (default 0); `--device`
defaults to `cpu`; `run-all` takes `--out outputs/`. Use `--force` to ignore
caches.

## Repository tree

```
├── broadcast.mp4, tacticam.mp4   # input clips (see DATA_NOTICE.md)
├── DATA_NOTICE.md, LICENSE
├── docs/LABELLING.md             # how to hand-label pairs; labels.csv format
├── docs/assets/                  # one small labelsheet sample
├── pyproject.toml, requirements.txt, requirements-dev.txt
├── reports/                      # detection_stats.json, matching.json, metrics.json
├── scripts/update_readme_tables.py
├── src/crossview/
│   ├── __main__.py, cli.py
│   ├── io.py, detect.py, track.py, teams.py, teams_step.py
│   ├── features.py, match.py, metrics.py, eval.py, viz.py
├── tests/                        # pytest suite (light, no torch, no network)
└── .github/workflows/ci.yml
```

`outputs/` is rebuilt by `run-all` and is not committed. Cross-view accuracy
remains not measured until you add `data/labels.csv` (see
[docs/LABELLING.md](docs/LABELLING.md)).
