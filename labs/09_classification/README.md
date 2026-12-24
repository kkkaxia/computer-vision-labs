# Lab 9: classification

Recognising ten kinds of clothes on 28x28 pixel pictures (Fashion-MNIST), with networks trained from zero.

![Share of recognised pictures by class for two networks, and nine mistakes the better one was most sure of](figure.png)

## What came out

The variants are compared on 10,000 validation pictures:

| Network | Parameters | Epochs | Training | Validation |
|---|---:|---:|---:|---:|
| dense, 16 neurons | 12,730 | 10 | 87.8% | 86.2% |
| dense, 128 neurons | 101,770 | 3 | 87.6% | 87.1% |
| dense, 128 neurons | 101,770 | 10 | 91.4% | 88.3% |
| dense, 128 neurons | 101,770 | 25 | 94.6% | 88.2% |
| dense, 512 neurons | 407,050 | 10 | 92.3% | 87.9% |
| dense, 128 and 64 neurons | 109,386 | 10 | 91.5% | 87.5% |
| convolutional | 121,930 | 10 | 93.0% | **91.2%** |

- More epochs, more neurons and a second layer did not help the dense network. It gets 784 separate numbers and does not know which pixels are
  neighbours.
- The convolutional network has a similar number of parameters and is 3 points better.
- Test pictures were used once, for two networks: 87.6% for the dense one with 128 neurons and 90.6% for the convolutional one.
- Shirts are recognised in only 60% of cases. At this size they look like T-shirts, pullovers and coats.
- 209 of the 938 mistakes were made with a confidence above 90%, so confidence is not a proof. Some of these pictures look wrongly labelled: the first
  one in the figure is an ankle boot labelled as a sneaker.

Each variant was trained once, so differences below 1 point do not mean much.

## Code

[`src/cvlabs/fashion.py`](../../src/cvlabs/fashion.py), run with `python labs/09_classification/run.py` (about 10 minutes on a CPU, needs TensorFlow).

The first version compared all variants on the test set, which makes the best one look better than it is. It also had no convolutional network.
