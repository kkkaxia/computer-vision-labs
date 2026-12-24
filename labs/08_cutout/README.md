# Lab 8: cut-outs, depth and the portrait effect

Pretrained networks used for editing: removing the background, a montage, a depth map and blur that depends on distance.

![A motorcycle photo, guessed and measured depth, portrait effect, mask and montage](figure.png)

## What came out

- This photo comes from a dataset with depth measured by two cameras. The depth guessed from a single photo puts the pixels in nearly the
  same order: rank correlation 0.97. It is only an order. There are no metres in it.
- The mask is clean when the background is plain. For a cup on a table 1.7% of the pixels are uncertain, for the motorcycle in front of a full shelf
  12%. In the montage you can see remains of the shelf between the handlebars.
- The portrait effect uses both results. The mask keeps the motorcycle sharp, the depth decides how strongly the rest is blurred.

## Code

[`src/cvlabs/matting.py`](../../src/cvlabs/matting.py), run with `python labs/08_cutout/run.py`. The networks run through ONNX Runtime, without
PyTorch:

| Network | Task | Size | Licence |
|---|---|---:|---|
| U2-Net-p | mask of the main object | 4.6 MB | Apache-2.0 |
| Depth Anything Small, 8-bit | depth from one photo | 27.5 MB | Apache-2.0 |
