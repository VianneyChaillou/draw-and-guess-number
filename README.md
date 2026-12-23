# 🧠 Draw & Guess — Neural Network From Scratch

A real-time handwritten digit classifier powered by a custom-built **Multi-Layer Perceptron (MLP)** created entirely from scratch. This project was developed as the November entry for my *1 Project / Month* challenge, showcasing low-level Deep Learning and linear algebra without relying on ML frameworks like PyTorch, TensorFlow, or Scikit-learn.

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Pygame-CE](https://img.shields.io/badge/Pygame--CE-F1C40F?style=for-the-badge&logo=python)
![AI/ML](https://img.shields.io/badge/Deep_Learning-MLP_From_Scratch-FF6F00?style=for-the-badge)

## The Neural Engine

The entire training and inference pipeline runs purely on CPU using `NumPy` matrix operations and teaches a 3-layer neural network to recognize handwritten digits from Yann LeCun's MNIST dataset.

*   **Architecture (The Brain):** A fully connected network structured as `784 -> 128 -> 64 -> 10`. Each 28×28 grayscale drawing is flattened into a 784-dimensional vector and mapped to 10 output probabilities.
*   **Raw Binary Data Pipeline:** No high-level dataset loaders. The engine automatically downloads and parses raw gzipped **IDX binary files** via byte-offset `np.frombuffer` reads, normalizes pixels to `[0.0, 1.0]`, and applies vectorized One-Hot Encoding.
*   **Forward Pass & Activations:** Hidden layers compute Z = AW + b followed by **ReLU** non-linearity to extract spatial features. The output layer applies a **Softmax** function to produce a live probability distribution across digits 0–9.
*   **Backpropagation & Loss:** Error is measured via **Categorical Cross-Entropy**. Gradients (dW, db) are propagated backward from the output layer to the input layer by manually applying the matrix chain rule.
*   **Mini-Batch SGD & Checkpointing:** Trained over 15 epochs on 60,000 images using shuffled mini-batches of 64 and exponential learning rate decay (`0.1 -> 0.0488`), reaching **97.81% Test Accuracy** on 10,000 unseen digits in under 30 seconds.

## Technical Challenges & Optimizations

Building a Neural Network from scratch in pure `NumPy` and connecting it to a live human drawing canvas introduced several mathematical and engineering hurdles:

*   **The "Domain Shift" Trap (Mouse Drawings vs. MNIST):**
    * *Problem:* Even with **97.81%** accuracy on the MNIST test set, an MLP is not translation-invariant. Drawing a digit slightly off-center, too small, or with harsh binary edges caused frequent misclassifications.
    * *Solution:* Engineered a pure-NumPy real-time preprocessing pipeline that mirrors MNIST's original creation process on every mouse stroke:
        1.  **Anti-Aliased Brush:** Applies a smooth Gaussian-like intensity falloff to mimic pen strokes.
        2.  **Bounding Box & Bilinear Resize:** Dynamically crops the drawn digit and scales it to fit inside a 20×20 box using custom bilinear interpolation.
        3.  **Center-of-Mass Alignment:** Computes the pixel intensity barycenter and shifts the digit so its center of mass sits at `(14, 14)` before feeding it to the network.
*   **Vanishing Signals & Overfitting:**
    * *Problem:* Naive weight initialization degrades gradient flow across ReLU layers, and training past Epoch 12 caused training accuracy to climb to `99.76%` while test accuracy plateaued.
    * *Solution:* Applied **Kaiming He initialization** to preserve signal variance, paired with automatic **best-model checkpointing** (`saved_models/mnist_mlp.npz`) so the app always loads the peak generalization weights instantly without retraining.

## Showcase

### 1. Training Convergence (97.81% Test Accuracy)
<img src="./showcase/showcase1.png" alt="Training Output" width="800">

### 2. Real-Time Drawing & Softmax Predictions
<img src="./showcase/showcase2.gif" alt="Real-Time Drawing" width="800">

### 3. Off-Center Drawing & Auto-Centering Preview
<img src="./showcase/showcase3.gif" alt="Center of Mass Preprocessing" width="800">

## Execution

Ensure you have Python 3 installed.

```bash
# Install the required libraries
pip install numpy pygame-ce

# (Optional) Train the model from scratch and save weights
python src/train.py

# Launch the interactive drawing app (auto-trains if no weights are found)
python app.py
```

Controls: Left Click to draw | Right Click to erase | C or Space to clear | Esc to quit.
