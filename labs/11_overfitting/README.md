# Lab 11: overfitting

A network with 269,322 parameters gets only 1000 pictures from Fashion-MNIST and learns them almost by heart. The lab then tries ways to
prevent it.

![Loss by epoch on training and new pictures, and accuracy of eleven variants](figure.png)

## What came out

Accuracy on 10,000 validation pictures, mean of 3 runs. The test set is not used here.

| Variant | Training | New pictures |
|---|---:|---:|
| start: 1000 pictures, 40 epochs | 97.9% | 79.8% |
| 4000 pictures | 95.6% | **83.9%** |
| 250 pictures | 100.0% | 77.9% |
| dropout 0.5 | 95.8% | 81.2% |
| dropout 0.8 | 80.6% | 73.9% |
| L2 penalty 0.001 | 98.1% | 80.4% |
| small model, 32 neurons | 96.5% | 80.3% |
| early stopping | 91.3% | 79.4% |
| random shifts and turns | 83.1% | 77.2% |

- Four times more pictures add 4.1 points, more than any other method. The best of the rest, dropout 0.5, adds 1.4.
- Loss on new pictures is lowest in epoch 6 and then grows, but accuracy stays about the same. The network does not make more mistakes, it is
  just more sure of the wrong ones. That is why early stopping saves time here and does not raise accuracy.
- Patience 2 and 10 keep the weights of the same epoch. Patience 10 only takes twice as many epochs (17 instead of 9).
- Dropout 0.8 goes too far: the network no longer fits even the training pictures.
- Random shifts lower the result. Pictures in Fashion-MNIST are always centred, so the network practises on views it will never meet.

Differences below about 2 points are within the spread between runs and should not be read as a ranking.

## Code

[`src/cvlabs/fashion.py`](../../src/cvlabs/fashion.py), run with `python labs/11_overfitting/run.py` (about 6 minutes on a CPU). With `--draw` the
figure is redrawn from the saved numbers.
