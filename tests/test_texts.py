"""The numbers written in the two READMEs and in the tables of the lab pages must be the ones in results.json."""

from pathlib import Path

import pytest

from cvlabs import report

ROOT = Path(__file__).parents[1]
FOLDERS = {folder.name[:2]: folder for folder in (ROOT / "labs").iterdir() if (folder / "results.json").exists()}
SAVED = {number: report.load(folder) for number, folder in FOLDERS.items()}

EXACT = {0.295: 0.29496}  # saved with four places; rounding 0.295 again would give 30% instead of 29%


def percent(value: float, digits: int = 0) -> str:
    return f"{EXACT.get(value, value) * 100:.{digits}f}%"


def text_of(path: Path) -> str:
    """Text without line breaks and bold type."""
    return " ".join(path.read_text(encoding="utf-8").replace("**", "").split())


def readme_numbers() -> dict[str, tuple[str, str]]:
    """What the English and the Polish README have to say."""
    levels = SAVED["02"]["tonal_range"]
    turned, smaller = SAVED["04"]["rotation"]["30"], SAVED["04"]["scale_at_30_degrees"]["0.4"]
    turned, smaller = (percent(row["correct"] / row["matches"]) for row in (turned, smaller))
    coins, threshold = SAVED["06"]["coins"]["truth"], SAVED["06"]["coins"]["threshold_and_contours"]
    depth = f"{SAVED['08']['depth_rank_correlation']:.2f}"
    tested = SAVED["09"]["test"]
    dense, convolutional = (
        percent(tested[f"{n}, 10 epochs"]["test_accuracy"], 1) for n in ("dense 128", "convolutional")
    )
    street = SAVED["10"]["evaluation"]["s"]
    middle, high = (street["by_threshold"][t] for t in ("0.25", "0.7"))
    variants = SAVED["11"]["variants"]
    gain = variants["4000 pictures"]["validation_accuracy"] - variants["start: 1000 pictures"]["validation_accuracy"]
    gain = f"{gain * 100:.1f}"
    wrong, upright = SAVED["02"]["pixels_wrong_after_convertScaleAbs"], SAVED["05"]["shapes"]["upright_box"]
    return {
        "levels": (
            f"from {levels['hazy']} to {levels['hazy_equalised']} brightness levels",
            f"ma {levels['hazy_equalised']} poziomy jasności zamiast {levels['hazy']}",
        ),
        "turned": (f"{turned} of matches are correct", f"poprawnych jest {turned} dopasowań"),
        "smaller": (f"{smaller} when the copy is also", f"2,5 raza mniejsza, {smaller}."),
        "coins": (f"All {coins} coins", f"Wszystkie {coins} monety"),
        "threshold": (f"finds {threshold} objects", f"daje {threshold} obiekty"),
        "depth": (f"rank correlation {depth}", f"korelacja rang {depth}".replace(".", ",")),
        "convolutional": (f"gets {convolutional} on the test", f"ma {convolutional} na zbiorze".replace(".", ",")),
        "dense": (f"a dense one {dense}", f"gęsta {dense}".replace(".", ",")),
        "gain": (f"add {gain} points", f"daje {gain} punktu".replace(".", ",")),
        "objects": (
            f"{street['photos']} labelled photos with {street['objects']} people and cars",
            f"{street['photos']} oznaczonych zdjęciach, na których są {street['objects']} osoby i samochody",
        ),
        "threshold 0.25": (
            f"finds {percent(middle['recall'])} of the objects and {percent(middle['precision'])} of its boxes",
            f"znajduje {percent(middle['recall'])} obiektów, a {percent(middle['precision'])} jej ramek",
        ),
        "threshold 0.7": (
            f"correct ({percent(high['precision'])}), but {percent(1 - high['recall'])} of the objects",
            f"ramki ({percent(high['precision'])}), ale sieć pomija {percent(1 - high['recall'])} obiektów",
        ),
        "wrong pixels": (f"{percent(wrong)} of pixels wrong", f"{percent(wrong)} pikseli błędnych"),
        "upright box": (f"called squares, {percent(upright)}", f"za kwadraty, dokładność {percent(upright)}"),
    }


def table_rows() -> list[tuple[str, str]]:
    """Ends of the table rows on the lab pages."""
    noise, curves = SAVED["03"]["noise_share"], SAVED["03"]["psnr"]
    rows = []
    for share in (0.02, 0.16, 0.2, 0.3, 0.5):
        values = [curves[name][noise.index(share)] for name in ("median 3x3", "median 5x5", "gaussian 5x5")]
        rows.append(("03", f"| {percent(share)} | " + " | ".join(f"{value:.1f}" for value in values)))
    copies = {"30 degrees": SAVED["04"]["rotation"]["30"], "90 degrees": SAVED["04"]["rotation"]["90"]}
    copies |= {f"scale {scale}": SAVED["04"]["scale_at_30_degrees"][scale] for scale in ("0.5", "0.4", "0.3")}
    for name, row in copies.items():
        share = percent(row["correct"] / row["matches"])
        rows.append(("04", f"{name} | {row['matches']} | {row['correct']} ({share})"))
    for row in SAVED["09"]["validation"].values():
        accuracy = f"{percent(row['train_accuracy'], 1)} | {percent(row['validation_accuracy'], 1)}"
        rows.append(("09", accuracy))
    for size in ("nano", "s"):
        rows.append(("10", f"YOLOX-{size} | {SAVED['10']['evaluation'][size]['ap50']:.2f}"))
        for threshold, row in SAVED["10"]["evaluation"][size]["by_threshold"].items():
            rows.append(("10", f"{float(threshold):.2f} | {percent(row['precision'])} | {percent(row['recall'])}"))
    for name, row in SAVED["11"]["variants"].items():
        if name not in ("dropout 0.2", "stop early, patience 10"):  # not in the table
            accuracy = f"{percent(row['train_accuracy'], 1)} | {percent(row['validation_accuracy'], 1)}"
            rows.append(("11", accuracy))
    return rows


@pytest.mark.parametrize(("english", "polish"), readme_numbers().values(), ids=readme_numbers())
def test_readme_numbers_are_the_saved_ones(english, polish):
    assert english in text_of(ROOT / "README.md")
    assert polish in text_of(ROOT / "README.pl.md")


@pytest.mark.parametrize(("lab", "row"), table_rows())
def test_tables_on_the_lab_pages_have_the_saved_numbers(lab, row):
    assert row in text_of(FOLDERS[lab] / "README.md").replace(" dB", "")
