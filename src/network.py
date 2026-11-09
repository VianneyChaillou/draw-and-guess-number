import numpy as np


class NeuralNetwork:
    def __init__(self, layer_sizes=None, seed=42):
        """
        Initialize the Multi-Layer Perceptron (MLP) weights and biases.

        Args:
            layer_sizes (list): Number of units in each layer (including input and output).
            seed (int): Random seed for reproducibility.
        """
        if layer_sizes is None:
            layer_sizes = [784, 128, 64, 10]

        np.random.seed(seed)
        self.layer_sizes = layer_sizes
        self.num_layers = len(layer_sizes) - 1  # Number of weight layers (3)
        self.params = {}
        self.cache = {}  # Stores intermediate Z and A tensors for backpropagation

        # Initialize weights (He initialization) and biases (zeros)
        for l in range(1, self.num_layers + 1):
            n_in = layer_sizes[l - 1]
            n_out = layer_sizes[l]

            self.params[f"W{l}"] = np.random.randn(n_in, n_out).astype(np.float32) * np.sqrt(2.0 / n_in)
            self.params[f"b{l}"] = np.zeros((1, n_out), dtype=np.float32)

    @staticmethod
    def relu(Z):
        """Compute the Rectified Linear Unit (ReLU) activation element-wise."""
        return np.maximum(0.0, Z)

    @staticmethod
    def relu_derivative(Z):
        """Compute the derivative of ReLU: 1.0 where Z > 0, else 0.0."""
        return (Z > 0).astype(np.float32)

    @staticmethod
    def softmax(Z):
        """Compute the numerically stable Softmax activation row-wise."""
        Z_shifted = Z - np.max(Z, axis=1, keepdims=True)
        exp_Z = np.exp(Z_shifted)
        return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)

    def forward(self, X):
        """
        Perform the forward pass through all layers of the network.

        Args:
            X (np.ndarray): Input batch of shape (m, 784).

        Returns:
            np.ndarray: Output probability distribution A_L of shape (m, 10).
        """
        self.cache["A0"] = X
        A = X

        # 1. Hidden layers (l = 1 to num_layers - 1) -> Linear + ReLU
        for l in range(1, self.num_layers):
            W = self.params[f"W{l}"]
            b = self.params[f"b{l}"]

            Z = A @ W + b
            A = self.relu(Z)

            self.cache[f"Z{l}"] = Z
            self.cache[f"A{l}"] = A

        # 2. Output layer (l = num_layers) -> Linear + Softmax
        l_out = self.num_layers
        W_out = self.params[f"W{l_out}"]
        b_out = self.params[f"b{l_out}"]

        Z_out = A @ W_out + b_out
        A_out = self.softmax(Z_out)

        self.cache[f"Z{l_out}"] = Z_out
        self.cache[f"A{l_out}"] = A_out

        return A_out

    @staticmethod
    def compute_loss(Y_hat, Y):
        """
        Compute the multi-class Categorical Cross-Entropy loss.

        Args:
            Y_hat (np.ndarray): Predicted probabilities of shape (m, 10).
            Y (np.ndarray): One-hot encoded ground truth labels of shape (m, 10).

        Returns:
            float: Scalar average cross-entropy loss across the batch.
        """
        m = Y.shape[0]
        # Clip probabilities to avoid log(0) -> NaN
        Y_hat_clipped = np.clip(Y_hat, 1e-15, 1.0 - 1e-15)
        loss = -np.sum(Y * np.log(Y_hat_clipped)) / m
        return float(loss)

    def backward(self, Y):
        """
        Perform backpropagation to compute gradients of loss w.r.t. all parameters.

        Args:
            Y (np.ndarray): One-hot encoded ground truth labels of shape (m, 10).

        Returns:
            dict: Gradients dictionary containing dW1, db1, ..., dWL, dbL.
        """
        m = Y.shape[0]
        grads = {}
        L = self.num_layers

        # 1. Output layer gradient: dZ_L = (A_L - Y) / m
        A_L = self.cache[f"A{L}"]
        dZ = (A_L - Y) / m

        # 2. Loop backward from layer L down to layer 1
        for l in range(L, 0, -1):
            A_prev = self.cache[f"A{l - 1}"]
            W = self.params[f"W{l}"]

            # Parameter gradients for layer l
            grads[f"dW{l}"] = A_prev.T @ dZ
            grads[f"db{l}"] = np.sum(dZ, axis=0, keepdims=True)

            # Propagate gradient to previous layer (if not at input layer)
            if l > 1:
                Z_prev = self.cache[f"Z{l - 1}"]
                dA_prev = dZ @ W.T
                dZ = dA_prev * self.relu_derivative(Z_prev)

        return grads

    def update_params(self, grads, learning_rate):
        """Update network weights and biases using Vanilla Stochastic Gradient Descent (SGD)."""
        for l in range(1, self.num_layers + 1):
            self.params[f"W{l}"] -= learning_rate * grads[f"dW{l}"]
            self.params[f"b{l}"] -= learning_rate * grads[f"db{l}"]

    def predict(self, X):
        """Return the predicted class index (0-9) for each input sample."""
        probs = self.forward(X)
        return np.argmax(probs, axis=1)

    def save(self, filepath):
        """Save all model weights and biases into a compressed .npz archive."""
        np.savez_compressed(filepath, **self.params, layer_sizes=np.array(self.layer_sizes))
        print(f"Model parameters successfully saved to '{filepath}'.")

    def load(self, filepath):
        """Load model weights and biases from a .npz archive."""
        data = np.load(filepath)
        if "layer_sizes" in data:
            self.layer_sizes = data["layer_sizes"].tolist()
            self.num_layers = len(self.layer_sizes) - 1
        for l in range(1, self.num_layers + 1):
            self.params[f"W{l}"] = data[f"W{l}"]
            self.params[f"b{l}"] = data[f"b{l}"]
        print(f"Model parameters successfully loaded from '{filepath}'.")


if __name__ == "__main__":
    # Sanity check: Overfitting a tiny batch of 5 samples to verify Forward + Backward + SGD
    net = NeuralNetwork([784, 128, 64, 10])
    dummy_X = np.random.rand(5, 784).astype(np.float32)
    dummy_Y = np.eye(10, dtype=np.float32)[:5]  # Classes 0, 1, 2, 3, 4

    initial_probs = net.forward(dummy_X)
    initial_loss = net.compute_loss(initial_probs, dummy_Y)

    # Perform 10 steps of gradient descent on the same batch
    for _ in range(10):
        probs = net.forward(dummy_X)
        grads = net.backward(dummy_Y)
        net.update_params(grads, learning_rate=0.1)

    final_probs = net.forward(dummy_X)
    final_loss = net.compute_loss(final_probs, dummy_Y)

    print(f"Output probabilities shape: {final_probs.shape}")
    print(f"Initial Loss: {initial_loss:.4f} -> Loss after 10 SGD steps: {final_loss:.4f}")
    print(f"Predictions (expected [0 1 2 3 4]): {net.predict(dummy_X)}")