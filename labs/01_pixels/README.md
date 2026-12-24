# Lab 1: pixels

A picture is an array of rows, columns and channels. The lab goes through the basic operations on it: cropping, painting a
border, changing the order of channels, gray scale and the negative.

![Eight versions of one photo: original, crop, border, swapped channels, gray, negative, red and blue channel](figure.png)

## What came out

- The photo has 400 rows, 600 columns and 3 channels. The first index is the row, so `photo[50, 100]` is a point 50 pixels
  from the top.
- Red and blue swapped give no error message. It is easy to miss, because gray and green objects look right.
  [Lab 10](../10_detection/README.md) shows what this mistake costs a detector.
- Gray is not a plain mean of the channels. Green has a weight of 0.587, blue only 0.114.

## Code

[`src/cvlabs/pixels.py`](../../src/cvlabs/pixels.py), run with `python labs/01_pixels/run.py`.

`crop` raises an error when the rectangle does not fit. Plain slicing would return a smaller piece without a word.
