# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), versions follow [SemVer](https://semver.org/).

## [1.1.0] - 2026-12-24

### Added

- `notebooks/tour.ipynb`: detection on one photo, from the raw output of the network to boxes compared with labels. The tests run it.
- `labs/10_detection/threshold.gif` and its script `animate.py`: boxes on the same photo while the threshold goes from 0.02 to 0.90.
- A test that compares the numbers in both READMEs and in the tables of the lab pages with `results.json`.
- `Detector.prepare`, `raw` and `decode`, so that every step of the detection can be looked at. `read_labels` and `draw` moved from lab 10 to the
  package.
- `pixels.read`, which raises an error for a missing file. `cv2.imread` returns `None`.

### Fixed

- The test of the saved numbers accepted a difference of 1.5, so 0.87 and 0.1 passed as equal. Counts must now be equal and decimals may differ
  by 0.001. All saved numbers passed the stricter test and none was changed.
- One exception has its own limit: ORB matches in lab 4 may differ by 5, because they depend on the build of OpenCV.

## [1.0.0] - 2026-12-24

### Changed

- Notebooks became one package, `cvlabs`, with a script, a page and saved numbers for every lab.
- Labs measure their results: PSNR in lab 3, checked matches in lab 4, shapes with known names in lab 5, a known number of coins in lab 6,
  measured depth in lab 8, precision and recall in lab 10.
- Pictures handed out in class are replaced with openly licensed ones.
- Lab 9 compares networks on validation pictures and uses the test set once, at the end.
- Lab 10 uses YOLOX (Apache-2.0) instead of YOLOv8 (AGPL-3.0).

### Fixed

- Lab 2: `cv2.convertScaleAbs` with a negative bias turned the darkest pixels bright. On the test photo 45% of the pixels were wrong.
- Lab 5: a rectangle turned by about 45 degrees was called a square. On 600 random shapes accuracy went from 97% to 100%.
- Lab 5: noise is removed with a median before the threshold. Morphology after it left many small objects.
- Lab 6: `cv2.HoughLinesP` returns a different array in OpenCV 5, which stopped the script.

### Added

- Labs 5, 6 and 8 to 11. Their first versions are not in the history.
- Tests on pictures with known answers, and a test that every saved number can be reproduced.
- README in English and Polish.

## [0.1.0] - 2026-11-20

- Notebooks of labs 1 to 4 from the course.
