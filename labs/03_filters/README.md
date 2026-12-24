# Lab 3: filters

Removing salt-and-pepper noise, blurring, sharpening, and cleaning binary pictures with morphology.

![Four versions of a noisy photo and a chart of PSNR against the share of damaged pixels](figure.png)

## What came out

PSNR compares the filtered photo with the undamaged one, so "looks better" becomes a number.

| Damaged pixels | median 3x3 | median 5x5 | Gaussian 5x5 |
|---:|---:|---:|---:|
| 2% | **29.8 dB** | 26.8 | 27.0 |
| 16% | **27.9 dB** | 26.5 | 21.0 |
| 20% | **26.6 dB** | 26.3 | 19.9 |
| 30% | 22.3 | **25.8 dB** | 17.6 |
| 50% | 14.4 | **22.1 dB** | 14.3 |

- In the first version I wrote that the 5x5 median is the best choice at 16% noise. By eye it is, because no dots are left. By PSNR
  the 3x3 median is closer to the original up to 20%, because it blurs less detail.
- Sharpening after a 7x7 blur raises PSNR from 27.0 to 28.6 dB. Edges come back, fine texture does not.
- Order matters in morphology. On a noisy silhouette, opening and then closing leaves 2 objects, the other order leaves 39. The
  median leaves 1, which is the right number.

## Code

[`src/cvlabs/filters.py`](../../src/cvlabs/filters.py) and [`src/cvlabs/morphology.py`](../../src/cvlabs/morphology.py), run with
`python labs/03_filters/run.py`.
