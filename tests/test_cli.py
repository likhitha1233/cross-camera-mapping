import sys

import pytest

from crossview import cli

COMMANDS = ["detect", "teams", "features", "match", "eval", "render", "labelsheet", "run-all"]


def test_parser_requires_a_command():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args([])


def test_help_exits_cleanly_for_every_command():
    for command in COMMANDS:
        with pytest.raises(SystemExit) as excinfo:
            cli.build_parser().parse_args([command, "--help"])
        assert excinfo.value.code == 0


def test_defaults_are_cpu_and_seeded():
    args = cli.build_parser().parse_args(["detect"])

    assert args.device == "cpu"
    assert args.seed == 0
    assert args.command == "detect"


def test_eval_default_bootstrap_resamples():
    args = cli.build_parser().parse_args(["eval"])

    assert args.boot == 1000


def test_match_accepts_all_feature_choices():
    for choice in ("auto", "meanbgr", "hsvhist", "dino"):
        args = cli.build_parser().parse_args(["match", "--feature", choice])
        assert args.feature == choice


def test_association_defaults_are_derived_and_gate_is_explicit():
    args = cli.build_parser().parse_args(["match"])

    assert args.max_cost is None
    assert args.team_gate in (None, "on", "off")
    off = cli.build_parser().parse_args(["match", "--team-gate", "off"])
    assert off.team_gate == "off"


def test_importing_the_package_keeps_the_heavy_stack_out():
    import importlib

    for name in (
        "crossview.io",
        "crossview.track",
        "crossview.teams",
        "crossview.features",
        "crossview.match",
        "crossview.metrics",
        "crossview.eval",
        "crossview.viz",
        "crossview.detect",
        "crossview.teams_step",
    ):
        importlib.import_module(name)

    for heavy in ("torch", "ultralytics", "timm"):
        assert heavy not in sys.modules
