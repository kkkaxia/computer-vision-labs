"""The numbers in results.json, and therefore on the lab pages, must follow from the code."""

import runpy
from pathlib import Path

import pytest

from cvlabs import report

LABS = Path(__file__).parents[1] / "labs"


@pytest.mark.parametrize("lab", ["01_pixels", "02_intensity", "03_filters", "04_keypoints", "05_shapes", "06_edges"])
def test_running_a_lab_again_gives_the_saved_numbers(lab, tmp_path, monkeypatch):
    script = LABS / lab / "run.py"
    copy = tmp_path / "run.py"
    copy.write_text(script.read_text(encoding="utf-8"), encoding="utf-8")
    runpy.run_path(str(copy), run_name="__main__")
    assert (tmp_path / "figure.png").stat().st_size > 10_000
    assert _flat(report.load(tmp_path)) == pytest.approx(_flat(report.load(LABS / lab)), rel=0.03, abs=1.5)


def _flat(value, name=""):
    if isinstance(value, dict):
        return {k: v for key, item in value.items() for k, v in _flat(item, f"{name}/{key}").items()}
    if isinstance(value, list):
        return {k: v for i, item in enumerate(value) for k, v in _flat(item, f"{name}/{i}").items()}
    return {name: value}
