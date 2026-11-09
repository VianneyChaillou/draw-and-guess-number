import os
import sys
import time
import numpy as np

# Ensure project root is in sys.path when running `python src/train.py`
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import load_data
from src.network import NeuralNetwork


def compute_accuracy(y_pred, y_true):
    """Compute classification accuracy percentage between predicted and true class indices."""
    return float(np.mean(y_pred == y_true) * 100.0)


def create_mini_batches(X, Y_oh, batch_size=64):
    """Shuffle dataset and yield mini-batches of (X_batch, Y_batch)."""
    m = X.shape[0]
    indices = np.random.permutation(m)
    X_shuffled = X[indices]
    Y_shuffled = Y_oh[indices]

    for start_idx in range(0, m, batch_size):
        end_idx = start_idx + batch_size
        yield X_shuffled[start_idx:end_idx], Y_shuffled[start_idx:end_idx]


def train_model(
    layer_sizes=None,
    epochs=15,
    batch_size=64,
    initial_lr=0.1,
    lr_decay=0.95,
    save_path="saved_models/mnist_mlp.npz",
):
    """
    Train the MLP on MNIST using Mini-Batch SGD and save the best model weights.
    """
    if layer_sizes is None:
        layer_sizes = [784, 128, 64, 10]

    # 1. Load dataset
    X_train, Y_train_oh, y_train, X_test, Y_test_oh, y_test = load_data()

    # 2. Initialize neural network
    net = NeuralNetwork(layer_sizes=layer_sizes, seed=42)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    best_test_acc = 0.0
    print(
        f"\nStarting training: Architecture={layer_sizes} | "
        f"Epochs={epochs} | Batch Size={batch_size} | Initial LR={initial_lr}\n"
        + "-" * 85
    )

    # 3. Training loop
    for epoch in range(1, epochs + 1):
        start_time = time.time()
        current_lr = initial_lr * (lr_decay ** (epoch - 1))

        # Mini-batch SGD step
        for X_batch, Y_batch in create_mini_batches(X_train, Y_train_oh, batch_size):
            net.forward(X_batch)
            grads = net.backward(Y_batch)
            net.update_params(grads, learning_rate=current_lr)

        # Evaluate at the end of the epoch on full train and test sets
        train_probs = net.forward(X_train)
        train_loss = net.compute_loss(train_probs, Y_train_oh)
        train_acc = compute_accuracy(np.argmax(train_probs, axis=1), y_train)

        test_probs = net.forward(X_test)
        test_loss = net.compute_loss(test_probs, Y_test_oh)
        test_acc = compute_accuracy(np.argmax(test_probs, axis=1), y_test)

        elapsed = time.time() - start_time

        print(
            f"Epoch {epoch:02d}/{epochs:02d} ({elapsed:.2f}s) | "
            f"LR: {current_lr:.4f} | "
            f"Train Loss: {train_loss:.4f} - Acc: {train_acc:.2f}% | "
            f"Test Loss: {test_loss:.4f} - Acc: {test_acc:.2f}%"
        )

        # Save checkpoint if test accuracy improved
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            net.save(save_path)

    print("-" * 85)
    print(f"Training complete! Best Test Accuracy: {best_test_acc:.2f}%")
    print(f"Best model weights saved to: '{save_path}'")


if __name__ == "__main__":
    train_model()