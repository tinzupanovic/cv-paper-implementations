# Neural networks from scratch

A personal learning repository for implementing neural network architectures in
PyTorch, without using prebuilt torchvision models. These are architecture
implementations and small forward-pass examples, rather than training pipelines
or pretrained models.

## Credit

I followed [freeCodeCamp.org’s Vision Transformer from Scratch Tutorial](https://www.youtube.com/watch?v=4XgDdxpXHEQ),
developed by Tunga Bayrak, for the Vision Transformer implementation.

The other implementations are adapted from **Aladdin Persson’s**
[YouTube tutorials](https://www.youtube.com/@AladdinPersson) and
[Machine Learning Collection](https://github.com/aladdinpersson/Machine-Learning-Collection).

The upstream MIT copyright and permission notice is preserved in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Architectures

| Architecture | Python implementation | Notebook | Input shape | Output shape |
| --- | --- | --- | --- | --- |
| Transformer | [transformer.py](transformer/transformer.py) | [Notebook](transformer/transformer.ipynb) | Source `(N, S)`, decoder input `(N, T)` | `(N, T, V)` |
| Vision Transformer (ViT-B/16) | [vit.py](vit/vit.py) | [Notebook](vit/vit.ipynb) | `(N, 3, 224, 224)` | `(N, 1000)` |
| EfficientNet B0–B7 | [efficientnet.py](efficientnet/efficientnet.py) | [Notebook](efficientnet/efficientnet.ipynb) | `(N, 3, 224, 224)` for B0 | `(N, 1000)` |
| LeNet-style | [lenet.py](lenet/lenet.py) | [Notebook](lenet/lenet.ipynb) | `(N, 1, 32, 32)` | `(N, 10)` |
| VGG16 | [vgg.py](vgg/vgg.py) | [Notebook](vgg/vgg.ipynb) | `(N, 3, 224, 224)` | `(N, 1000)` |
| U-Net | [unet.py](unet/unet.py) | [Notebook](unet/unet.ipynb) | `(N, 1, 572, 572)` | `(N, 2, 388, 388)` |
| ResNet-50 v1.5 | [resnet.py](resnet/resnet.py) | [Notebook](resnet/resnet.ipynb) | `(N, 3, 224, 224)` | `(N, 1000)` |
| YOLOv1 | [yolo.py](yolov1/yolo.py) | [Notebook](yolov1/yolo.ipynb) | `(N, 3, 448, 448)` | `(N, 7, 7, 30)` |
| YOLOv3 | [yolo.py](yolov3/yolo.py) | [Notebook](yolov3/yolo.ipynb) | `(N, 3, 416, 416)` | `(N, 3, 13, 13, 25)`, `(N, 3, 26, 26, 25)`, `(N, 3, 52, 52, 25)` |

`N` is the batch size. Classification models return raw class scores (logits).
U-Net returns per-pixel scores, and the YOLO models return raw detection predictions.

- **Transformer** uses six encoder and six decoder layers, eight attention heads,
  512-dimensional embeddings, and sinusoidal positions. Each of the `T` decoder
  tokens receives logits over the `V` target vocabulary entries. The source has
  `S` tokens. The notebook feeds `trg[:, :-1]` to predict `trg[:, 1:]`.
  Set `shared_vocab=True` when both sides use the same token IDs, as in the paper.
- **Vision Transformer** splits each image into 196 patches of 16 × 16 pixels.
  A learned class token brings the sequence to 197 tokens. After 12 encoder
  layers, the classifier uses the class token to predict image labels.
- **EfficientNet** scales the channel widths, block counts, and input resolution
  across B0–B7. Use `model = EfficientNet(version="b2", num_classes=10)` for
  a ten-class B2 model. Its recommended input side length is `model.resolution` (260 pixels).
- **LeNet:** scaled tanh activations and average pooling, with a linear classifier.
  This is a simplified LeNet-style model, not an exact reproduction of the original
  trainable subsampling, partially connected C3, and RBF output layer.
- **VGG16:** 13 convolutional layers and three linear layers, with ReLU, max pooling,
  and classifier dropout. No batch normalization. The classifier expects a
  `7 × 7` feature map, as produced by the documented input size.
- **ResNet-50:** bottleneck blocks in stages of `(3, 4, 6, 3)`, batch normalization,
  and projected shortcuts when shapes change. Downsampling is in the bottleneck’s
  `3 × 3` convolution (v1.5), rather than the original first `1 × 1` convolution.

- **U-Net:** unpadded double convolutions, max pooling, transposed convolutions,
  and center-cropped encoder features concatenated into the decoder. Output covers
  the central region of the input. This implements the core architecture; the
  paper’s training recipe, dropout, and overlap-tile inference are not included.

- **YOLOv1:** 24 convolutions and two dense layers. Each grid cell predicts
  20 class scores and two sets of five box values with the default settings.

- **YOLOv3:** Darknet-53 backbone with three prediction scales, returned from
  coarsest to finest. Each grid cell has three anchors. Each anchor predicts four
  box values, one objectness logit, and one logit per class. The default 20 classes
  give 25 values per anchor. Set `num_classes=80` for 85 values per anchor.

Original papers: [Attention Is All You Need](https://arxiv.org/abs/1706.03762),
[An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929),
[EfficientNet](https://proceedings.mlr.press/v97/tan19a.html),
[LeNet](https://yann.lecun.com/exdb/publis/pdf/lecun-98.pdf),
[VGG](https://arxiv.org/abs/1409.1556),
[ResNet](https://arxiv.org/abs/1512.03385),
[U-Net](https://arxiv.org/abs/1505.04597),
[YOLOv1](https://arxiv.org/abs/1506.02640), and
[YOLOv3](https://arxiv.org/abs/1804.02767).

## Environment

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run from
this repository’s root:

```sh
uv sync --locked
code .
```

Python 3.12 is pinned in `.python-version`. Dependencies are locked in `uv.lock`;
`uv` creates a shared `.venv` and can download Python when needed.

In VS Code, install the recommended extensions and select `.venv/bin/python` as
both the Python interpreter and the notebook kernel. Notebook working directories
are configured to the repository root. For GPU-specific installations, use the
[PyTorch installation guide](https://pytorch.org/get-started/locally/).

## Use a model

Run Python from the repository root, for example with `uv run python`:

```python
import torch
from resnet.resnet import ResNet

model = ResNet().eval()
with torch.inference_mode():
    scores = model(torch.randn(1, 3, 224, 224))
print(scores.shape)  # torch.Size([1, 1000])
```

Other models can be imported from their respective packages:

```python
from efficientnet.efficientnet import EfficientNet
from lenet.lenet import LeNet
from transformer.transformer import Transformer
from unet.unet import Unet
from vgg.vgg import VGG_net
from vit.vit import VisionTransformer
from yolov1.yolo import YOLOv1
from yolov3.yolo import YOLOv3
```

Models start with random weights. Use `model.train()`
when training, and `model.eval()` for inference, especially for dropout and batch
normalization. VGG16 has about 138 million parameters and needs substantial memory.

## Development

Experiment in each architecture’s notebook and keep the corresponding `.py`
implementation in sync. To update dependencies or check formatting:

```sh
uv add <package>
uv run ruff check .
uv run ruff format --check .
```

Before committing notebooks, clear outputs and execution counts:

```sh
uv run jupyter nbconvert --clear-output --inplace \
  lenet/lenet.ipynb vgg/vgg.ipynb resnet/resnet.ipynb unet/unet.ipynb \
  yolov1/yolo.ipynb yolov3/yolo.ipynb efficientnet/efficientnet.ipynb \
  transformer/transformer.ipynb vit/vit.ipynb
```

The `.gitignore` excludes virtual environments, datasets, checkpoints, logs, and
common credential files. Keep local secrets outside source files and notebook
cells; an ignore rule cannot protect a secret written into tracked content.
