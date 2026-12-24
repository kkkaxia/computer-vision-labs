# Lab 2: brightness, contrast, histogram

Brightening, stronger contrast, histogram equalisation, a thumbnail and rotation.

![Two damaged photos next to correct versions, a hazy photo before and after equalisation, a rotated photo and a thumbnail](figure.png)

## What came out

- `photo + 80` on 8-bit values wraps around after 255. Half of the pixels (50%) get a wrong value, and the brightest places
  turn dark.
- `cv2.convertScaleAbs(photo, alpha=1.35, beta=-40)` computes the absolute value. A black pixel becomes 40 instead of 0. On this
  photo 45% of the pixels are wrong in at least one channel. The first version of the lab had this bug.
- Equalisation helps only where the histogram is narrow. The hazy photo used 58 of 256 levels, after equalisation 242. The normal
  photo already used 232, so it gained almost nothing.

## Code

[`src/cvlabs/intensity.py`](../../src/cvlabs/intensity.py) and [`src/cvlabs/geometry.py`](../../src/cvlabs/geometry.py), run with
`python labs/02_intensity/run.py`.

`linear` calculates in floating point and cuts the result to 0..255 at the end. That one function replaces all the brightness and
contrast variants of the first version.
