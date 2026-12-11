# Small Vision Transformer (ViT) from Scratch

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-green)

A compact, educational implementation of a **Vision Transformer** in PyTorch, trained from random initialization (no pretrained weights) to classify handwritten digits **0 vs 1** from the scikit-learn Digits dataset.

## Highlights

- Full ViT pipeline in one notebook: patch embedding, CLS token, positional embeddings, Transformer encoder, classification head.
- Runs on CPU in seconds. The dataset ships with scikit-learn, so there is nothing to download.
- Every step is commented, so it works as a learning reference for a robotic vision lab.

## Results

| Metric | Value |
|---|---|
| Training images | 288 |
| Test images | 72 |
| Epochs | 20 |
| Final test accuracy | **100%** |

> The 0-vs-1 task is deliberately easy, so the result shows the pipeline works. It is not a benchmark. Expect lower accuracy on harder pairs or on all 10 classes.

## Model architecture

| Component | Setting |
|---|---|
| Input | 1 x 8 x 8 grayscale image |
| Patch size | 2 x 2, giving 16 patches |
| Patch embedding | `Conv2d(1, 32, kernel=2, stride=2)` |
| Tokens | 16 patches + 1 learnable CLS token = 17 |
| Positional embedding | Learnable, shape `1 x 17 x 32` |
| Encoder | 1 `TransformerEncoderLayer`, 4 heads, FFN dim 64, dropout 0.1 |
| Head | `Linear(32, 2)` on the CLS token |
| Loss / optimizer | CrossEntropy / Adam, lr = 1e-3, batch size 16 |

## Pipeline

1. Load Digits (1797 images, 8x8) and keep digits 0 and 1 (360 images).
2. Scale pixels from [0, 16] to [0, 1] and add a channel dimension.
3. Stratified 80/20 train/test split (`random_state=42`).
4. Train for 20 epochs, then evaluate on the held-out set.
5. Predict a single image and save weights to `small_vit_digits.pth`.

## Getting started

```bash
git clone https://github.com/saas29/small-vit-digits.git
cd small-vit-digits
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook small_vit_digits.ipynb
```

Run all cells top to bottom. A GPU is used automatically if available.

## Loading the saved weights

```python
model = SmallViT().to(device)
model.load_state_dict(torch.load("small_vit_digits.pth", map_location=device))
model.eval()
```

## Repository structure

```
.
├── small_vit_digits.ipynb   # full walkthrough: data, model, training, evaluation
├── requirements.txt
├── LICENSE
└── README.md
```

## Possible extensions

- Classify all 10 digits.
- Add more encoder layers and attention heads, then compare accuracy.
- Visualize attention maps from the CLS token.
- Try larger datasets such as MNIST with a bigger patch grid.

## License

Released under the [MIT License](LICENSE).
