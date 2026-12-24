# Lab 4: keypoints

Finding corners, describing them with ORB and matching a photo with its rotated and smaller copy.

![Matches between a photo and its rotated, smaller copy, and charts of all and correct matches](figure.png)

## What came out

I rotate and scale the copy myself, so I know where every point should land. A match is correct when it hits that place within
3 pixels.

| Copy | Matches | Correct |
|---|---:|---:|
| rotated by 30 degrees | 353 | 330 (93%) |
| rotated by 90 degrees | 362 | 318 (88%) |
| rotated by 30 degrees, scale 0.5 | 177 | 131 (74%) |
| rotated by 30 degrees, scale 0.4 | 146 | 86 (59%) |
| rotated by 30 degrees, scale 0.3 | 124 | 33 (27%) |

- Rotation is not a problem for ORB, because it turns the descriptor along with the point.
- A strong change of scale is. The first version counted only matches, so 153 of them at scale 0.4 looked like a decent result.
- Shi-Tomasi finds all 49 inner corners of a tilted chessboard. The mean error is 0.84 pixels, and 0.10 after `cornerSubPix`.

## Code

[`src/cvlabs/keypoints.py`](../../src/cvlabs/keypoints.py), run with `python labs/04_keypoints/run.py`.

In a real task the transform is unknown. Then wrong matches are rejected with RANSAC while the transform is being estimated.
