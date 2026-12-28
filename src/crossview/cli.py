"""Command line interface: ``python -m crossview <command>``."""

from __future__ import annotations

import argparse
import json


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--root", default=None, help="repository root (default: detected from the package)")
    parser.add_argument("--seed", type=int, default=0, help="random seed")


def _team_gate_default() -> str:
    from . import match

    return "on" if match.TEAM_GATE_DEFAULT else "off"


def _add_detector_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--weights", default=None, help="detector weights (default: yolov8s.pt)")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=1920)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--tracker", default="bytetrack.yaml")
    parser.add_argument("--min-box-height", type=float, default=30.0)
    parser.add_argument("--min-aspect", type=float, default=1.2)
    parser.add_argument("--min-grass-fraction", type=float, default=0.4)
    parser.add_argument("--force", action="store_true", help="ignore caches and recompute")


def _add_association_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--max-cost", type=float, default=None,
                        help="pairs above this cosine cost stay unmatched (default: 95th percentile of E1 split-track distances)")
    parser.add_argument("--team-gate", choices=["on", "off"], default=None,
                        help=f"allow pairs only inside the same joint team cluster (default: {_team_gate_default()})")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m crossview",
        description="Track players in two camera views and match their tracks one-to-one.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    detect = sub.add_parser("detect", help="YOLOv8 person detection plus ByteTrack, cached per view")
    _add_common(detect)
    _add_detector_args(detect)
    detect.add_argument("--samples", type=int, default=4, help="annotated sample frames to write")

    team_parser = sub.add_parser("teams", help="cluster tracks of both views jointly from torso colour")
    _add_common(team_parser)
    team_parser.add_argument("--k", type=int, default=3)
    team_parser.add_argument("--min-frames", type=int, default=8)

    feat = sub.add_parser("features", help="cache appearance features per view")
    _add_common(feat)
    feat.add_argument("--min-frames", type=int, default=8)
    feat.add_argument("--device", default="cpu")
    feat.add_argument("--view", choices=["both", "broadcast", "tacticam"], default="both")
    feat.add_argument("--skip-dino", action="store_true", help="do not load DINOv2")
    feat.add_argument("--force", action="store_true", help="ignore the feature cache")

    match = sub.add_parser("match", help="one-to-one association between the two views")
    _add_common(match)
    match.add_argument("--feature", default="auto", choices=["auto", "meanbgr", "hsvhist", "dino"])
    _add_association_args(match)
    match.add_argument("--min-frames", type=int, default=8)

    evaluation = sub.add_parser("eval", help="E1 split-track, E2 perturbation, E3 labels")
    _add_common(evaluation)
    evaluation.add_argument("--feature", default="auto", choices=["auto", "meanbgr", "hsvhist", "dino"])
    evaluation.add_argument("--min-frames", type=int, default=8)
    evaluation.add_argument("--boot", type=int, default=1000, help="bootstrap resamples")
    evaluation.add_argument("--device", default="cpu")
    _add_association_args(evaluation)

    render = sub.add_parser("render", help="side-by-side video with shared ids and colours")
    _add_common(render)
    render.add_argument("--no-gif", action="store_true")

    sheet = sub.add_parser("labelsheet", help="contact sheets of every track and of every team cluster")
    _add_common(sheet)
    sheet.add_argument("--min-frames", type=int, default=8)
    sheet.add_argument("--cell", type=int, default=112)
    sheet.add_argument("--cols", type=int, default=8)

    run_all = sub.add_parser("run-all", help="run detect, teams, features, match, eval, render, labelsheet")
    _add_common(run_all)
    _add_detector_args(run_all)
    run_all.add_argument("--out", default=None, help="outputs directory (default: <root>/outputs)")
    run_all.add_argument("--k", type=int, default=3)
    run_all.add_argument("--min-frames", type=int, default=8)
    run_all.add_argument("--feature", default="auto", choices=["auto", "meanbgr", "hsvhist", "dino"])
    _add_association_args(run_all)
    run_all.add_argument("--boot", type=int, default=1000)
    run_all.add_argument("--skip-dino", action="store_true")
    run_all.add_argument("--no-gif", action="store_true")
    return parser


def _run_all(args: argparse.Namespace) -> dict:
    from . import detect, eval as eval_mod, features, io, match, teams_step, viz

    if args.out:
        out = args.out
        if not str(out).startswith("/") and ":" not in str(out):
            out = io.root_path(args.root) / str(out)
        io.set_outputs_dir(out)
    gate = (args.team_gate or _team_gate_default()) == "on"
    detect.run(
        args.root,
        weights=args.weights,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        tracker=args.tracker,
        min_box_height=args.min_box_height,
        min_aspect=args.min_aspect,
        min_grass_fraction=args.min_grass_fraction,
        force=args.force,
    )
    for view in ("broadcast", "tacticam"):
        viz.annotate_sample_frames(view, args.root, count=3)
    teams_step.cluster(args.root, k=args.k, seed=args.seed, min_frames=args.min_frames)
    teams_step.stats(args.root, min_frames=args.min_frames)
    for view in ("broadcast", "tacticam"):
        features.extract_view(
            view,
            root=args.root,
            min_frames=args.min_frames,
            use_dino=not args.skip_dino,
            device=args.device,
            force=args.force,
        )
    match.run(
        args.root,
        feature=args.feature,
        max_cost=args.max_cost,
        team_gate_on=gate,
        min_frames=args.min_frames,
    )
    eval_mod.run(
        args.root,
        min_frames=args.min_frames,
        resamples=args.boot,
        seed=args.seed,
        max_cost=args.max_cost,
        feature=args.feature,
        team_gate_on=gate,
        device=args.device,
    )
    viz.render_side_by_side(args.root, write_gif=not args.no_gif)
    viz.labelsheet(args.root, min_frames=args.min_frames)
    viz.cluster_sheets(args.root, min_frames=args.min_frames)
    return {"status": "ok", "reports": ["reports/detection.json", "reports/detection_stats.json", "reports/matching.json", "reports/metrics.json"]}


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    from . import io

    io.seed_everything(args.seed)

    if args.command == "detect":
        from . import detect, viz

        detect.run(
            args.root,
            weights=args.weights,
            conf=args.conf,
            imgsz=args.imgsz,
            device=args.device,
            tracker=args.tracker,
            min_box_height=args.min_box_height,
            min_aspect=args.min_aspect,
            min_grass_fraction=args.min_grass_fraction,
            force=args.force,
        )
        if args.samples:
            written = []
            for view in ("broadcast", "tacticam"):
                written.extend(viz.annotate_sample_frames(view, args.root, count=args.samples))
            result = {"annotated_frames": written}
        else:
            result = {"annotated_frames": []}
    elif args.command == "teams":
        from . import teams_step

        teams_step.cluster(args.root, k=args.k, seed=args.seed, min_frames=args.min_frames)
        result = teams_step.stats(args.root, min_frames=args.min_frames)
    elif args.command == "features":
        from . import features

        result = {}
        views = ("broadcast", "tacticam") if args.view == "both" else (args.view,)
        for view in views:
            result[view] = features.extract_view(
                view,
                root=args.root,
                min_frames=args.min_frames,
                use_dino=not args.skip_dino,
                device=args.device,
                force=args.force,
            )
    elif args.command == "match":
        from . import match

        gate = (args.team_gate or _team_gate_default()) == "on"
        result = match.run(
            args.root,
            feature=args.feature,
            max_cost=args.max_cost,
            team_gate_on=gate,
            min_frames=args.min_frames,
        )
        result = {
            "feature": result["feature"],
            "max_cost": result["max_cost"],
            "max_cost_source": result["max_cost_source"],
            "team_gate": result["team_gate"],
            "new": result["new"]["stats"],
            "greedy": result["greedy"]["stats"],
        }
    elif args.command == "eval":
        from . import eval as eval_mod

        gate = (args.team_gate or _team_gate_default()) == "on"
        result = eval_mod.run(
            args.root,
            min_frames=args.min_frames,
            resamples=args.boot,
            seed=args.seed,
            max_cost=args.max_cost,
            feature=args.feature,
            team_gate_on=gate,
            device=args.device,
        )
        result = {key: result[key] for key in ("e1", "e2", "e3", "matching", "threshold")}
    elif args.command == "render":
        from . import viz

        result = viz.render_side_by_side(args.root, write_gif=not args.no_gif)
    elif args.command == "labelsheet":
        from . import viz

        result = viz.labelsheet(args.root, min_frames=args.min_frames, cell=args.cell, cols=args.cols)
        result.update(viz.cluster_sheets(args.root, min_frames=args.min_frames, cell=args.cell, cols=args.cols))
    elif args.command == "run-all":
        result = _run_all(args)
    else:  # pragma: no cover - argparse guarantees a command
        parser.error(f"unknown command {args.command}")
        return 2

    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
