# Handwritten Digit Recognition with LeNet-5

A from-scratch implementation of the classic **LeNet-5** convolutional neural network in PyTorch, trained on the MNIST dataset, with a small drawing GUI for testing the model on your own handwriting.

## Results

| Metric | Value |
|---|---|
| Test accuracy | **98.96%** |
| Test loss | 0.0395 |
| Parameters | ~61,700 |
| Epochs | 10 |

## Model architecture

Based on LeCun et al., 1998, *"Gradient-Based Learning Applied to Document Recognition"*.

| Layer | Operation | Output shape |
|---|---|---|
| Input | | 1 × 32 × 32 |
| C1 | Conv 5×5, 6 filters + Tanh | 6 × 28 × 28 |
| S2 | Avg pool 2×2 | 6 × 14 × 14 |
| C3 | Conv 5×5, 16 filters + Tanh | 16 × 10 × 10 |
| S4 | Avg pool 2×2 | 16 × 5 × 5 |
| C5 | Conv 5×5, 120 filters + Tanh | 120 × 1 × 1 |
| F6 | Linear 120 → 84 + Tanh | 84 |
| Output | Linear 84 → 10 | 10 |

Differences from the original paper: C3 is fully connected to the previous layer's maps (the paper used a sparse connection table), and the output is a standard linear layer instead of an RBF layer.

## Training setup

- **Dataset:** MNIST (60,000 train / 10,000 test), padded from 28×28 to 32×32
- **Normalization:** mean 0.1307, std 0.3081
- **Loss:** Cross-entropy
- **Optimizer:** Adam, learning rate 1e-3
- **Batch size:** 64 (train), 1000 (test)
- **Epochs:** 10

## Project structure

The notebook is built in parts:

1. Setup and data loading
2. LeNet-5 model definition
3. Training loop
4. Evaluation on the test set
5. Training curves (loss and accuracy per epoch)
6. Interactive drawing GUI

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/SamipTmg614/lenet5_imgrecognition
cd numberrecognition
```

### 2. Create a virtual environment and install dependencies

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux

pip install torch torchvision matplotlib pillow numpy jupyter
```

### 3. Run the notebook

```bash
jupyter notebook
```

Open the notebook and run the cells from top to bottom. MNIST is downloaded automatically into a `data/` folder on first run.

## Draw your own digits

draw_digits.py file opens a 280×280 canvas built with `tkinter`:

- Draw a digit with the mouse (white on black, like MNIST).
- The prediction and its confidence update each time you release the mouse button.
- Click **Clear** to start over.
- Close the window to continue running the notebook.

Your drawing is preprocessed to match MNIST before reaching the model: cropped to the digit's bounding box, scaled to fit 20×20 pixels, centered in a 28×28 frame, padded to 32×32, and normalized.

> `tkinter` ships with Python and cannot be installed with pip. If it is missing on Windows, rerun the Python installer, choose **Modify**, and enable **tcl/tk and IDLE**. The GUI needs a local Jupyter session and will not work on Colab or remote servers.

## Known limitations

- Mouse-drawn digits differ from MNIST's pen-written ones, so real-world accuracy is lower than the test score suggests.
- Common confusions: 4 vs 9, 1 vs 7, 3 vs 5.
- The test set is used for per-epoch monitoring, so a separate validation split would give a cleaner final estimate.

## Ideas for improvement

- Replace Tanh with ReLU and compare
- Add data augmentation (random shifts and rotations)
- Add a learning rate scheduler
- Use a proper train/validation/test split
- Train on EMNIST to recognize letters

## References

- Y. LeCun, L. Bottou, Y. Bengio, P. Haffner. *Gradient-Based Learning Applied to Document Recognition.* Proceedings of the IEEE, 1998.
- MNIST database: http://yann.lecun.com/exdb/mnist/

