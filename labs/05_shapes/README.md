# Lab 5: shapes and textures

Naming shapes with a few rules on their outline, and telling textures apart by histograms.

![A noisy board with named shapes and a chart of correctly named shapes against noise](figure.png)

## What came out

The board is drawn by the program, so the correct names are known. The test has 600 random shapes in random sizes and rotations.

- Without noise all 600 shapes are named correctly. The first version checked the side ratio on the upright bounding box and got 97%:
  a rectangle turned by about 45 degrees has a square box. The ratio now comes from `cv2.minAreaRect`.
- With 10% of damaged pixels, a 5x5 median before the threshold keeps 100%. Opening and closing after the threshold drops to 47%,
  because the erosion eats the corners that the rules count.
- Brick, grass and gravel photos: comparing brightness histograms is right in 73% of the tiles, and only 43% in different light. Local binary
  patterns give 99% and 100%, because they compare neighbouring pixels instead of absolute brightness.

## Code

[`src/cvlabs/shapes.py`](../../src/cvlabs/shapes.py), [`src/cvlabs/textures.py`](../../src/cvlabs/textures.py) and the board generator
[`src/cvlabs/synthetic.py`](../../src/cvlabs/synthetic.py), run with `python labs/05_shapes/run.py`.

The rules know four shapes. Anything with five or more corners that is not round is called `other`.
