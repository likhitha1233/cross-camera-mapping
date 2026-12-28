# Hand labelling the cross-view pairs

The project measures within-view retrieval (E1, E2). It does **not** claim a
cross-view accuracy, because there is no ground truth for the two clips. If you
want that number, label the pairs by hand.

## 1. Make the contact sheets

```bash
python -m crossview run-all --skip-dino   # or: python -m crossview labelsheet
```

This writes `outputs/labelsheet_broadcast.jpg` and
`outputs/labelsheet_tacticam.jpg`. Each tile is one track's representative
(medoid) torso crop, labelled with its track id. Samples are committed in
`docs/assets/`. The same command writes `outputs/cluster_sheet_<k>.jpg`: one
contact sheet per joint team cluster with the tracks of both views stacked
together, so you can check that a cluster means the same kit colour in both
camera views.

## 2. Look at the clips

Both views are short and unsynchronised, so a pair means "the same person is
visible in both views", not "at the same time".

- `broadcast.mp4` is a 5.3 s LFCTV feed: a tight shot of one player, then a
  wider goal-mouth shot.
- `tacticam.mp4` is an 8.2 s tactical camera from high behind the half-way line
  with about twenty players in red and white kits.

## 3. Fill data/labels.csv

Create the file `data/labels.csv` (not committed: it is derived work, and the
clips are not redistributable):

```csv
tacticam_track,broadcast_track
12,4
14,7
```

- One row per pair you are sure about.
- `tacticam_track` and `broadcast_track` are the ids printed on the sheets.
- Only use ids that appear on both sheets.
- If you cannot tell two players apart (same kit, tiny crops, backs turned),
  leave them out. A small clean set beats a large guessed set.

## 4. Re-run the evaluation

```bash
python -m crossview match
python -m crossview eval
python scripts/update_readme_tables.py
```

`reports/metrics.json` then contains `e3` with `precision_at_1`, `coverage`,
`one_to_one_accuracy` and the ranking statistics for the labelled pairs. The
README table switches from "not measured" to the measured numbers.

## Honest limits

- Twenty labelled pairs is enough to show a trend, not to claim a benchmark.
- Appearances in the two views differ in scale, blur and colour. If the numbers
  are poor, report them; the point of the baseline comparison is that it is
  measured on the same inputs.
