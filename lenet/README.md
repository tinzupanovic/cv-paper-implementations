# LeNet

`lenet.py` contains the reusable model; `lenet.ipynb` contains the notebook
implementation and a forward-pass example.

```python
from lenet.lenet import LeNet
```

Expected input: `(N, 1, 32, 32)`. Output: `(N, 10)` raw class scores.

This simplified LeNet-style architecture uses scaled tanh and average pooling.
Its pooling, C3 connectivity, and linear output differ from the original LeNet-5.

Adapted from [Aladdin Persson’s tutorials](https://www.youtube.com/@AladdinPersson)
and [Machine Learning Collection](https://github.com/aladdinpersson/Machine-Learning-Collection).
See the root README and third-party notices for credits and implementation notes.
