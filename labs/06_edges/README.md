# Lab 6: edges and the Hough transform

Canny edges, straight lines on a chessboard and counting coins in two ways.

![Coins found by the Hough transform and by a threshold, and a chart of circles against the number of votes](figure.png)

## What came out

There are 24 coins on the photo.

- The Hough transform finds all 24, but only for 20 to 30 votes (`param2`). With 15 votes it reports 35 circles, with 40 only 18.
- One threshold for the whole photo (Otsu, 105) and contours give 22. The background in the top left corner is as bright as the coins, so
  three of them merge with it.
- Canny on a photo with 4% noise: only 41% of the marked pixels are real edges. After a 5x5 median it is 94%, but half of the weak edges
  are gone (recall 50%).
- On a tilted chessboard the number of segments falls from 38 to 21 when the votes go from 40 to 120.

## Code

[`src/cvlabs/edges.py`](../../src/cvlabs/edges.py), run with `python labs/06_edges/run.py`.

`cv2.HoughLinesP` returns an array of a different shape in OpenCV 4 and 5, which stopped the first version. The function now works with both.
