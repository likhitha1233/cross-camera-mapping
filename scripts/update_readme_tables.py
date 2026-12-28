#!/usr/bin/env python3
"""Fill the README tables from the JSON files in reports/.

Every number in the README tables comes from a command that stored its result
in reports/*.json. Run this after `python -m crossview run-all`:

    python scripts/update_readme_tables.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
README = ROOT / "README.md"


def load(name: str) -> dict | None:
    path = REPORTS / name
    if not path.is_file():
        print(f"warning: {path} is missing", file=sys.stderr)
        return None
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def fmt(value, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def fmt_ci(ci) -> str:
    if not ci:
        return "—"
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def replace_block(text: str, name: str, body: str) -> str:
    begin = f"<!-- BEGIN:{name} -->"
    end = f"<!-- END:{name} -->"
    if begin not in text or end not in text:
        raise SystemExit(f"README.md is missing the {name} markers")
    start = text.index(begin) + len(begin)
    stop = text.index(end)
    return text[:start] + "\n" + body.strip() + "\n" + text[stop:]


def detection_table(stats: dict) -> str:
    lines = [
        "| View | Frames | Frames with detections | Detections | Detections / frame (max) | Box height median (px) | Tracks | Tracks ≥ 8 frames | Track length (min / median / max) | Team cluster sizes | Silhouette |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for view, row in stats["views"].items():
        sizes = " / ".join(str(size) for size in row.get("team_cluster_sizes", [])) or "—"
        silhouette = row.get("team_silhouette")
        lines.append(
            "| {view} | {frames} | {withdets} | {dets} | {per_frame} ({max_frame}) | {height} | {tracks} | {long} | {lmin} / {lmed} / {lmax} | {sizes} | {sil} |".format(
                view=view,
                frames=row.get("frames"),
                withdets=int(row.get("frames", 0)) - int(row.get("frames_without_detections", 0)),
                dets=row.get("detections"),
                per_frame=fmt(row.get("detections_per_frame_mean"), 2),
                max_frame=row.get("detections_per_frame_max"),
                height=fmt(row.get("box_height_px_median"), 0),
                tracks=row.get("tracks"),
                long=row.get("tracks_at_least_min_frames"),
                lmin=row.get("track_length_min"),
                lmed=fmt(row.get("track_length_median"), 1),
                lmax=row.get("track_length_max"),
                sizes=sizes,
                sil=fmt(silhouette, 2) if silhouette is not None else "n/a (k=1)",
            )
        )
    lines.append("")
    lines.append(
        "Team clustering: {mode}; joint silhouette = {joint}. Cluster ids are shared by both views.".format(
            mode=stats.get("team_clustering", "joint k-means over both views"),
            joint=fmt(stats.get("joint_silhouette"), 2) if stats.get("joint_silhouette") is not None else "—",
        )
    )
    return "\n".join(lines)


def ranking_table(payload: dict, section: str) -> str:
    lines = [
        "| View | Feature | Team gating | Tracks | Precision@1 | Precision@1 95% CI | Precision@5 | MRR | Random P@1 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for view, per_feature in payload.get(section, {}).items():
        for feature, cells in per_feature.items():
            if not isinstance(cells, dict) or "ungated" not in cells:
                lines.append(f"| {view} | {feature} | — | {cells.get('tracks', 0)} | too few tracks | — | — | — | — |")
                continue
            for gating in ("ungated", "gated"):
                cell = cells[gating]
                lines.append(
                    "| {view} | {feature} | {gating} | {tracks} | {p1} | {ci} | {p5} | {mrr} | {rand} |".format(
                        view=view,
                        feature=feature,
                        gating=gating,
                        tracks=cell.get("tracks"),
                        p1=fmt(cell.get("precision_at_1")),
                        ci=fmt_ci(cell.get("precision_at_1_ci95")),
                        p5=fmt(cell.get("precision_at_5")),
                        mrr=fmt(cell.get("mrr")),
                        rand=fmt(cell.get("random_precision_at_1")),
                    )
                )
    return "\n".join(lines)


def threshold_note(metrics: dict) -> str:
    threshold = metrics.get("threshold", {})
    derivation = threshold.get("derivation") or metrics.get("max_cost_derivation") or {}
    per_view = derivation.get("per_view", {})
    view_text = ", ".join(
        f"{view}: {fmt(info.get('median'))} median / {fmt(info.get('p95'))} p95 over {info.get('tracks')} tracks"
        for view, info in per_view.items()
    )
    return (
        "Derived default `max_cost` = **{value}** ({source}; feature `{feature}`, {percentile:.0f}th percentile "
        "of the early-vs-late cosine distance of the same track, {tracks} eligible tracks in both views). "
        "Per view: {view_text}.".format(
            value=fmt(threshold.get("max_cost_default")),
            source=threshold.get("source", "derived from E1 split-track distances"),
            feature=threshold.get("feature") or derivation.get("feature") or "auto",
            percentile=derivation.get("percentile", 95.0),
            tracks=derivation.get("tracks", 0),
            view_text=view_text or "—",
        )
    )


def sensitivity_table(metrics: dict) -> str:
    rows = metrics.get("sensitivity") or []
    lines = [
        "| max_cost | Matched pairs | Unmatched query | Unmatched gallery | Mean similarity of matched pairs |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        mark = " **(default)**" if row.get("is_default") else ""
        lines.append(
            "| {mc}{mark} | {pairs} | {uq} | {ug} | {sim} |".format(
                mc=fmt(row.get("max_cost"), 2),
                mark=mark,
                pairs=row.get("matched_pairs"),
                uq=row.get("unmatched_query"),
                ug=row.get("unmatched_gallery"),
                sim=fmt(row.get("mean_similarity")),
            )
        )
    return "\n".join(lines)


def matching_table(payload: dict) -> str:
    matching = payload["matching"]
    new = matching["new"]
    greedy = matching["greedy"]
    lines = [
        "| Method | Pairs | Distinct partners | Pairs sharing a partner | Unmatched query | Unmatched gallery | Similarity (mean / min) | Median winner margin |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
        "| New: one-to-one `linear_sum_assignment` | {pairs} | {distinct} | {shared} | {unmatched} | {unmatched_b} | {sim} | {margin} |".format(
            pairs=new.get("pairs"),
            distinct=new.get("pairs"),
            shared=0,
            unmatched=new.get("unmatched_a"),
            unmatched_b=new.get("unmatched_b"),
            sim=f"{fmt(new.get('similarity_mean'))} / {fmt(new.get('similarity_min'))}",
            margin=fmt(new.get("margin_median"), 4),
        ),
        "| Old: greedy per-query argmax | {pairs} | {distinct} | {shared} | {unmatched} | — | — | — |".format(
            pairs=greedy.get("pairs"),
            distinct=greedy.get("distinct_partners"),
            shared=greedy.get("shared_partners"),
            unmatched=greedy.get("unmatched_a"),
        ),
        "",
        "Feature: `{feature}`; team gate: `{gate}`; max_cost: {mc}; one-to-one rate: {rate}.".format(
            feature=matching.get("feature"),
            gate="on" if matching.get("team_gate") else "off",
            mc=fmt(matching.get("max_cost")),
            rate="yes" if new.get("one_to_one") else "NO",
        ),
    ]
    if new.get("one_to_one") is False:
        lines.append("")
        lines.append("**Warning:** the new matcher did not produce a one-to-one result.")
    return "\n".join(lines)


def main() -> int:
    text = README.read_text(encoding="utf-8")
    stats = load("detection_stats.json")
    metrics = load("metrics.json")

    if stats:
        text = replace_block(text, "detection-stats", detection_table(stats))
    if metrics:
        text = replace_block(text, "e1", ranking_table(metrics, "e1"))
        text = replace_block(text, "e2", ranking_table(metrics, "e2"))
        text = replace_block(text, "threshold", threshold_note(metrics))
        text = replace_block(text, "sensitivity", sensitivity_table(metrics))
        text = replace_block(text, "matching", matching_table(metrics))
        e3 = metrics.get("e3", {})
        measured = e3.get("status") == "measured"
        note = (
            f"Cross-view accuracy against {e3.get('labelled_pairs')} hand labels: "
            f"precision@1 {fmt(e3.get('precision_at_1'))}, one-to-one accuracy {fmt(e3.get('one_to_one_accuracy'))}, "
            f"coverage {fmt(e3.get('coverage'))}."
            if measured
            else "**Cross-view accuracy: not measured (no ground truth); see [docs/LABELLING.md](docs/LABELLING.md).**"
        )
        text = replace_block(text, "cross-view-status", note)

    README.write_text(text, encoding="utf-8")
    print(f"updated {README}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
