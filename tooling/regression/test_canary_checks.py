"""Tests for canary_checks.py.    pytest tooling/regression/test_canary_checks.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import canary_checks as cc                    # noqa: E402
import performance_tracking as pt             # noqa: E402
import scaling_common as sc                   # noqa: E402

_TEST = "cone|back|1024x1008x992|2"


def _cell(**changes):
    return {"geometry": "cone", "op": "back", "size": "1024x1008x992", "n_devices": 2, "min_ms": 1000.0,
            "mem_mb": 500.0, "speedup": 1.9, "is_sharded": True,
            "fingerprint": {"shape": [2], "dtype": "float32", "sum": 10.0, "mean": 5.0, "l2norm": 7.0}, **changes}


def _run_file(tmp_path, name, **changes):
    """Write a run file whose gate comes from the real gate, and return its path."""
    config = pt.Config()
    pt.apply_time_limits(config, "gpu")
    def run(cell):
        return {"platform": "gpu", "cells": [cell]}
    gate = pt.gate_run(run(_cell(**changes)), [("prior:x.yaml", run(_cell()))], config)
    path = str(tmp_path / name)
    sc.save_yaml(path, {"gate": gate})
    return path


def _lines(capsys, *args):
    """Return the lines that canary_checks.py prints for the given run files."""
    capsys.readouterr()                       # Discard what save_yaml printed.
    assert cc.main(["warnings", *args]) == 0
    return capsys.readouterr().out.splitlines()


def test_time_and_memory_need_a_second_night(tmp_path, capsys):
    slow = _run_file(tmp_path, "slow.yaml", min_ms=1300.0)
    large = _run_file(tmp_path, "large.yaml", mem_mb=600.0)
    assert _lines(capsys, slow) == [f"warning {_TEST} time"]
    assert _lines(capsys, large) == [f"warning {_TEST} memory"]
    assert _lines(capsys, slow, slow) == [f"repeated {_TEST} time"]
    assert _lines(capsys, slow, large) == [f"warning {_TEST} time"]


def test_speedup_is_not_a_finding(tmp_path, capsys):
    assert _lines(capsys, _run_file(tmp_path, "run.yaml", speedup=1.0)) == []


def test_other_hard_lines_reject(tmp_path, capsys):
    wrong = {"shape": [2], "dtype": "float32", "sum": 11.0, "mean": 5.0, "l2norm": 7.0}
    assert _lines(capsys, _run_file(tmp_path, "wrong.yaml", fingerprint=wrong))[0].startswith("reject ")
    assert _lines(capsys, _run_file(tmp_path, "failed.yaml", failed=True))[0].startswith("reject ")
    assert _lines(capsys, _run_file(tmp_path, "lost.yaml", is_sharded=False))[0].startswith("reject ")


def test_missing_tests(tmp_path):
    config = pt.Config().to_dict()
    path = str(tmp_path / "regression_gpu_20261218T181123Z_ae82c8f5.yaml")
    sc.save_yaml(path, {"config": config})
    assert cc.missing_tests(str(tmp_path), "gpu") == []
    config["geom_sizes"]["translation"]["gpu"].pop()
    sc.save_yaml(path, {"config": config})
    assert cc.missing_tests(str(tmp_path), "gpu") == [
        "translation|back|15x3584x3584", "translation|direct_filter|15x3584x3584", "translation|forward|15x3584x3584"]
