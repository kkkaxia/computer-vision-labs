<a id="readme-top"></a>

<p align="right"><b>English</b> | <a href="README.pl.md">Polski</a></p>

<img src="docs/banner.png" alt="Banner with the title and a street photo on which a network marked buses, cars and a person" width="100%">

[![CI](https://img.shields.io/github/actions/workflow/status/kkkaxia/computer-vision-labs/ci.yml?style=for-the-badge&label=tests&color=1e2648)](https://github.com/kkkaxia/computer-vision-labs/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11+-1e2648?style=for-the-badge)
[![License: MIT](https://img.shields.io/badge/license-MIT-b5470f?style=for-the-badge)](LICENSE)

# Computer vision labs

Ten labs, from single pixels to object detection. Every lab checks its result against a known answer: undamaged photos, labelled
objects, counted coins or measured depth.

[Labs](#labs) | [Detection](#detection-choosing-the-threshold) | [Mistakes found](#mistakes-found-while-rewriting) | [Run it](#run-it) | [Structure](#structure)

## Labs

<table>
<tr>
<td width="50%"><a href="labs/01_pixels/README.md"><img src="docs/cards/01_pixels.jpg" alt="Cup photo, right half with red and blue swapped" width="100%"></a><br><b><a href="labs/01_pixels/README.md">1. Pixels</a></b><br>Channels, cropping, gray scale. A swapped channel order gives no error message.</td>
<td width="50%"><a href="labs/02_intensity/README.md"><img src="docs/cards/02_intensity.jpg" alt="Hazy photo of a cup, right half after histogram equalisation" width="100%"></a><br><b><a href="labs/02_intensity/README.md">2. Brightness and contrast</a></b><br>Equalisation widens a hazy photo from 58 to 242 brightness levels.</td>
</tr>
<tr>
<td><a href="labs/03_filters/README.md"><img src="docs/cards/03_filters.jpg" alt="Cup photo with noise, right half after a median filter" width="100%"></a><br><b><a href="labs/03_filters/README.md">3. Filters</a></b><br>The 3x3 median is best up to 20% of damaged pixels, above that the 5x5 one.</td>
<td><a href="labs/04_keypoints/README.md"><img src="docs/cards/04_keypoints.jpg" alt="Lines joining matching points of a photo and its rotated copy" width="100%"></a><br><b><a href="labs/04_keypoints/README.md">4. Keypoints</a></b><br>ORB: 93% of matches are correct after a 30 degree turn, 59% when the copy is also 2.5 times smaller.</td>
</tr>
<tr>
<td><a href="labs/05_shapes/README.md"><img src="docs/cards/05_shapes.jpg" alt="Noisy board with triangles, rectangles, a square and a circle, each with its name" width="100%"></a><br><b><a href="labs/05_shapes/README.md">5. Shapes and textures</a></b><br>Six hundred random shapes named correctly, also with 10% of damaged pixels.</td>
<td><a href="labs/06_edges/README.md"><img src="docs/cards/06_edges.jpg" alt="Ancient coins, each circled by the Hough transform" width="100%"></a><br><b><a href="labs/06_edges/README.md">6. Edges and Hough transform</a></b><br>All 24 coins found under uneven light. A single threshold finds 22 objects.</td>
</tr>
<tr>
<td><a href="labs/08_cutout/README.md"><img src="docs/cards/08_cutout.jpg" alt="Motorcycle in a garage, right half shown as a depth map" width="100%"></a><br><b><a href="labs/08_cutout/README.md">8. Cut-outs and depth</a></b><br>Depth guessed from one photo agrees with two cameras: rank correlation 0.97.</td>
<td><a href="labs/09_classification/README.md"><img src="docs/cards/09_classification.jpg" alt="Bars with the share of recognised pictures for ten kinds of clothes" width="100%"></a><br><b><a href="labs/09_classification/README.md">9. Classification</a></b><br>A small convolutional network gets 90.6% on the test set, a dense one 87.6%. Shirts remain hard.</td>
</tr>
<tr>
<td><a href="labs/10_detection/README.md"><img src="docs/cards/10_detection.jpg" alt="Street with boxes around buses, cars and a person" width="100%"></a><br><b><a href="labs/10_detection/README.md">10. Object detection</a></b><br>YOLOX without a detection framework: box decoding, IoU, non-maximum suppression and AP are part of this code.</td>
<td><a href="labs/11_overfitting/README.md"><img src="docs/cards/11_overfitting.jpg" alt="Accuracy on training and new pictures for 1000 and 4000 training pictures" width="100%"></a><br><b><a href="labs/11_overfitting/README.md">11. Overfitting</a></b><br>Four times more pictures add 4.1 points, more than dropout, L2 or early stopping.</td>
</tr>
</table>

Lab 7 was a written project plan, so it has no code.

## Detection: choosing the threshold

A detector gives every box a confidence. Where to cut it off depends on which mistake costs more, so both kinds of mistakes are counted
on 300 labelled photos with 2193 people and cars.

<img src="labs/10_detection/figure.png" alt="Street with detected objects and precision-recall curves of YOLOX-nano and YOLOX-s with thresholds 0.05, 0.25 and 0.7" width="100%">

With a threshold of 0.25 YOLOX-s finds 66% of the objects and 74% of its boxes are correct. At 0.7 nearly every box is correct (96%), but
60% of the objects are missed. Details are on the [page of lab 10](labs/10_detection/README.md).

The notebook [`notebooks/tour.ipynb`](notebooks/tour.ipynb) follows one photo from the raw output of the network to the boxes. The street has ten
labelled people and cars, and the network reports ten as well. Two of its boxes are wrong and two objects are missed.

<img src="labs/10_detection/threshold.gif" alt="Animation: the threshold goes up from 0.02 to 0.90, boxes on a street photo disappear and the numbers of correct, wrong and missed objects change" width="100%">

The same photo with the threshold going up. At 0.02 eight of the sixteen boxes are wrong. At 0.9 no wrong box is left, but nine of the ten objects
are missed. The bus is not counted, because the labels list only people and cars.

## Mistakes found while rewriting

The first versions were notebooks where a picture that looked fine was enough. Measuring showed what the eye had missed.

| Lab | Mistake | Effect | Now |
|---|---|---|---|
| 2 | `convertScaleAbs` with a negative bias | 45% of pixels wrong, dark areas brightened | limits applied after the calculation |
| 4 | counting all matches | at scale 0.4 four matches in ten were wrong | each match checked against the known transform |
| 5 | side ratio from the upright box | turned rectangles called squares, 97% accuracy | rotated rectangle, 100% |
| 6 | array shape from OpenCV 4 | script stopped on OpenCV 5 | works with both |

## Run it

```bash
git clone https://github.com/kkkaxia/computer-vision-labs.git
cd computer-vision-labs
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python labs/06_edges/run.py
```

Every lab has its own `run.py`, which writes `figure.png` and `results.json` next to itself. Labs 1 to 6 need nothing more. Labs 8 and 10 download
pretrained networks once. Labs 9 and 11 train networks and need `pip install -e ".[train]"` (TensorFlow).

Tests: `pytest`. They run labs 1 to 6 again, compare the numbers with the saved ones, and check the numbers in this file and in the tables of the
lab pages. `pytest --nbmake notebooks` runs the notebook. The first run downloads two small networks and YOLOX-s, 44 MB in total.

## Structure

```text
labs/            one folder per lab: page, script, figure, numbers
notebooks/       tour.ipynb, detection on one photo step by step
src/cvlabs/
  pixels.py, intensity.py, geometry.py, filters.py, morphology.py
  keypoints.py   corners, ORB, matching
  shapes.py, textures.py, synthetic.py
  edges.py       Canny, Hough transform
  matting.py     masks, montage, depth, portrait effect
  detection.py   YOLOX, IoU, suppression, precision and recall
  fashion.py     networks for Fashion-MNIST
  weights.py     downloads networks and checks their checksums
data/            two photos, labels, sources and licences
tests/           pictures and boxes with known answers, numbers in the texts
```

## Limitations

- The networks in labs 8 and 10 are pretrained. Here they are only used and measured, not trained.
- The evaluation in lab 10 covers only photos with at least one car, so its AP cannot be compared with the official COCO table.
- The rules in lab 5 know four shapes and expect dark objects on a light background.

## About

Coursework from Computer Vision at Lublin University of Technology, autumn 2026. The first notebooks are in the
[history](https://github.com/kkkaxia/computer-vision-labs/commits/main), the code was rewritten in December 2026.
Pictures and their licences are listed in [`data/README.md`](data/README.md).

Contact: [mail@kkkaxia.com](mailto:mail@kkkaxia.com), [LinkedIn](https://www.linkedin.com/in/kateryna-zinchuk-951a0134a)

<p align="right">(<a href="#readme-top">back to top</a>)</p>
