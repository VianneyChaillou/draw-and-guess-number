import os
import gzip
import urllib.request
import numpy as np

BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = {
    "train_img": "train-images-idx3-ubyte.gz",
    "train_lbl": "train-labels-idx1-ubyte.gz",
    "test_img": "t10k-images-idx3-ubyte.gz",
    "test_lbl": "t10k-labels-idx1-ubyte.gz",
}


def download_mnist(data_dir="data"):
    """Download raw MNIST binary files if they do not exist locally."""
    os.makedirs(data_dir, exist_ok=True)
    for key, filename in FILES.items():
        filepath = os.path.join(data_dir, filename)
        if not os.path.exists(filepath):
            print(f"Downloading {filename}...")
            urllib.request.urlretrieve(BASE_URL + filename, filepath)
    print("MNIST dataset is ready in 'data/' directory.")


def load_images(filepath):
    """Read an IDX image file and return a normalized (m, 784) float32 matrix in [0.0, 1.0]."""
    with gzip.open(filepath, "rb") as f:
        # Skip the 16-byte header (magic number, num_images, rows, cols)
        data = np.frombuffer(f.read(), dtype=np.uint8, offset=16)
        # Flatten each 28x28 image into a 784 vector and normalize pixel values
        return data.reshape(-1, 784).astype(np.float32) / 255.0


def load_labels(filepath):
    """Read an IDX label file and return a 1D (m,) uint8 array of class indices."""
    with gzip.open(filepath, "rb") as f:
        # Skip the 8-byte header (magic number, num_labels)
        return np.frombuffer(f.read(), dtype=np.uint8, offset=8)


def one_hot_encode(y, num_classes=10):
    """Convert a 1D label array of shape (m,) into a one-hot matrix of shape (m, num_classes)."""
    one_hot = np.zeros((y.size, num_classes), dtype=np.float32)
    one_hot[np.arange(y.size), y] = 1.0
    return one_hot


def load_data(data_dir="data"):
    """Download, parse, normalize, and encode the full MNIST train and test sets."""
    download_mnist(data_dir)

    X_train = load_images(os.path.join(data_dir, FILES["train_img"]))
    y_train = load_labels(os.path.join(data_dir, FILES["train_lbl"]))
    X_test = load_images(os.path.join(data_dir, FILES["test_img"]))
    y_test = load_labels(os.path.join(data_dir, FILES["test_lbl"]))

    Y_train_oh = one_hot_encode(y_train)
    Y_test_oh = one_hot_encode(y_test)

    return X_train, Y_train_oh, y_train, X_test, Y_test_oh, y_test


if __name__ == "__main__":
    # Sanity check when running: python src/data_loader.py
    X_train, Y_train_oh, y_train, X_test, Y_test_oh, y_test = load_data()
    print(f"X_train shape: {X_train.shape} | dtype: {X_train.dtype} | range: [{X_train.min()}, {X_train.max()}]")
    print(f"Y_train_oh shape: {Y_train_oh.shape}")
    print(f"X_test shape:  {X_test.shape} | Y_test_oh shape: {Y_test_oh.shape}")
    print(f"Sample #0 raw label: {y_train[0]} -> One-Hot: {Y_train_oh[0]}")