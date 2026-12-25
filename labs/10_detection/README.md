# Lab 10: object detection

Finding people and cars with a pretrained network, and choosing the confidence threshold on labelled photos instead of by eye.

![Street in Singapore with boxes around buses, cars and a person, and precision-recall curves of two networks](figure.png)

## What came out

2193 people and cars labelled on 300 photos from COCO val2017, which were not used to train the networks. A detection is correct when it has the right
class and overlaps a labelled object with IoU of at least 0.5.

| Network | AP50 | Threshold | Precision | Recall |
|---|---:|---:|---:|---:|
| YOLOX-nano | 0.48 | 0.05 | 29% | 58% |
| | | 0.25 | 67% | 43% |
| | | 0.70 | 95% | 20% |
| YOLOX-s | **0.71** | 0.05 | 42% | 77% |
| | | 0.25 | 74% | 66% |
| | | 0.70 | 96% | 40% |

- A low threshold fits a system that must not miss anybody and has a person checking the alarms. A high one fits automatic tagging, where a
  wrong label is worse than a missing one.
- YOLOX-s has ten times more parameters. On two CPU cores one photo takes about 200 ms, with nano about 20 ms.
- Red and blue swapped on input lower AP50 of the nano network from 0.48 to 0.43. Nothing crashes, the results are just worse.
- On the photo above both networks report 4 cars at 0.7, as many as are labelled, but only 1 of 5 people. The others are a few pixels high.
- The right number of boxes can hide a mistake. The [notebook](../../notebooks/tour.ipynb) checks every box on the second photo from `data/`: YOLOX-s
  also reports 4 cars at 0.7 there, and one of them is wrong.
- The numbers come from OpenCV 5.1 on an x86 processor. On an Arm processor, with OpenCV 5.1 or 4.14, they change by up to 0.4 points.

![Animation: the threshold goes up, boxes on a street photo disappear, and the counts of correct, wrong and missed objects change](threshold.gif)

Green boxes are correct, orange ones are wrong, dotted blue ones mark missed objects. `python labs/10_detection/animate.py` draws the animation.

## Code

[`src/cvlabs/detection.py`](../../src/cvlabs/detection.py), run with `python labs/10_detection/run.py`. The network returns raw numbers for 3549 or 8400
grid cells. Everything after that is written here: decoding the boxes, IoU, non-maximum suppression, matching with labels, precision, recall and AP.
The tests compare the suppression with the OpenCV version.

The first version used Ultralytics YOLOv8. Its AGPL licence would extend to this repository, so the lab uses YOLOX (Apache-2.0).

Photo: SgTransport, [Mercedes-Benz O405G Hispano Mk2](https://www.flickr.com/photos/sgtransport/8195678412/), CC BY 2.0, boxes added. Animation: Elliott Brown,
[Golders Green Road, Golders Green - shops](https://www.flickr.com/photos/ell-r-brown/7871818696/), CC BY 2.0, cropped, boxes added.
