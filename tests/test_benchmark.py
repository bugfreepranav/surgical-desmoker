from __future__ import annotations

import subprocess
import sys

import pytest

from app.engine import DesmokeEngine
from benchmark_fps import parse_sizes, run_benchmark


def test_parse_sizes_and_validation():
    assert parse_sizes("256x320, 512x640") == [(256, 320), (512, 640)]
    for bad in ("", "256", "abcxdef", "100x100", "0x32", "4096x64"):
        with pytest.raises(ValueError):
            parse_sizes(bad)


def test_benchmark_runs_and_help(capsys: pytest.CaptureFixture[str]):
    engine = DesmokeEngine(img_size=(64, 64), auto_discover=False, device="cpu")
    results = run_benchmark(engine, sizes=[(64, 64)], warmup=1, runs=2)
    out = capsys.readouterr().out
    assert "demo_untrained" in out
    assert len(results) == 1
    r = results[0]
    assert (r.height, r.width) == (64, 64)
    assert r.runs == 2 and r.warmup == 1
    assert r.mean_total_ms > 0.0
    assert r.mean_inference_ms > 0.0
    assert r.fps > 0.0
    assert r.min_total_ms <= r.p50_total_ms <= r.max_total_ms

    proc = subprocess.run(
        [sys.executable, "benchmark_fps.py", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    for flag in ("--sizes", "--warmup", "--runs", "--ckpt", "--device"):
        assert flag in proc.stdout
