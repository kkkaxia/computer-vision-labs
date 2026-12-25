"""The numbers in results.json, and therefore on the lab pages, must follow from the code."""

import runpy
from pathlib import Path

import pytest

from cvlabs import report

LABS = Path(__file__).parents[1] / "labs"
QUICK = ["01_pixels", "02_intensity", "03_filters", "04_keypoints", "05_shapes", "06_edges"]

# ORB matches depend on the build of OpenCV. The saved ones come from version 5.1 on Linux. The macOS build of the same
# version differs by 1 match, version 4.14 by up to 5 (342 instead of 347). All other counts are equal in the three.
MATCHES_DIFFER_BY = 5
ORB_COUNTS = ("/rotation/", "/scale_at_30_degrees/")


@pytest.mark.parametrize("lab", QUICK)
def test_running_a_lab_again_gives_the_saved_numbers(lab, tmp_path):
    copy = tmp_path / "run.py"
    copy.write_text((LABS / lab / "run.py").read_text(encoding="utf-8"), encoding="utf-8")
    runpy.run_path(str(copy), run_name="__main__")
    assert (tmp_path / "figure.png").stat().st_size > 10_000
    assert differences(lab, report.load(LABS / lab), report.load(tmp_path)) == {}


@pytest.mark.parametrize("lab", QUICK)
def test_the_comparison_notices_every_changed_number(lab):
    for name, value in flat(report.load(LABS / lab)).items():
        if isinstance(value, int):
            changed = value + (MATCHES_DIFFER_BY + 1 if is_orb_count(lab, name) else 1)
        else:
            changed = value + 0.002
        assert not same(lab, name, value, changed), name


def differences(lab: str, saved: dict, found: dict) -> dict:
    saved, found = flat(saved), flat(found)
    assert saved.keys() == found.keys()
    return {name: (saved[name], found[name]) for name in saved if not same(lab, name, saved[name], found[name])}


def same(lab: str, name: str, saved, found) -> bool:
    """Counts must be equal. Decimals are saved with four places and may differ by 0.001."""
    if type(saved) is not type(found):
        return False
    if is_orb_count(lab, name):
        return abs(saved - found) <= MATCHES_DIFFER_BY
    if isinstance(saved, float):
        return found == pytest.approx(saved, rel=0, abs=0.001)
    return saved == found


def is_orb_count(lab: str, name: str) -> bool:
    return lab == "04_keypoints" and name.startswith(ORB_COUNTS)


def flat(value, name="") -> dict:
    if isinstance(value, dict):
        return {k: v for key, item in value.items() for k, v in flat(item, f"{name}/{key}").items()}
    if isinstance(value, list):
        return {k: v for i, item in enumerate(value) for k, v in flat(item, f"{name}/{i}").items()}
    return {name: value}
