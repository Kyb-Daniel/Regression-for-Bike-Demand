import numpy as np
import tensorflow as tf
from sklearn.linear_model import LinearRegression


#Linear Regression

def train_linear_regression(x_train: np.ndarray, y_train: np.ndarray) -> LinearRegression:
    """
    Fit a simple or multivariate linear regression model.

    Args:
        x_train: Feature array (n_samples, n_features).
        y_train: Target array (n_samples, 1).

    Returns:
        Fitted LinearRegression model.
    """
    model = LinearRegression()
    model.fit(x_train, y_train)
    return model


# Neural Networks

def build_linear_nn(normalizer: tf.keras.layers.Normalization) -> tf.keras.Sequential:
    """
    Single-layer neural network (equivalent to linear regression).
    Useful as a baseline to verify the normalizer setup.

    Args:
        normalizer: Pre-adapted Keras Normalization layer.
    """
    model = tf.keras.Sequential([
        normalizer,
        tf.keras.layers.Dense(1),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.1),
        loss="mean_squared_error",
    )
    return model


def build_deep_nn(normalizer: tf.keras.layers.Normalization, input_shape: int) -> tf.keras.Sequential:
    """
    Three-hidden-layer neural network for non-linear regression.

    Architecture:
        Normalization → Dense(32, relu) → Dense(32, relu) → Dense(32, relu) → Dense(1)

    Args:
        normalizer:   Pre-adapted Keras Normalization layer.
        input_shape:  Number of input features (used to adapt the normalizer).
    """
    model = tf.keras.Sequential([
        normalizer,
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(1),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="mean_squared_error",
    )
    return model


def make_normalizer(x_train: np.ndarray, input_shape: tuple) -> tf.keras.layers.Normalization:
    """
    Create and adapt a Keras Normalization layer to the training data.

    Args:
        x_train:     Training feature array.
        input_shape: Shape tuple passed to the Normalization layer.

    Returns:
        Adapted Normalization layer ready to use as first model layer.
    """
    normalizer = tf.keras.layers.Normalization(axis=-1)
    normalizer.adapt(x_train)
    return normalizer


def train_model(model: tf.keras.Sequential, x_train, y_train, x_val, y_val, epochs: int):
    """
    Train a Keras model and return the training history.

    Args:
        model:   Compiled Keras model.
        x_train: Training features.
        y_train: Training targets.
        x_val:   Validation features.
        y_val:   Validation targets.
        epochs:  Number of training epochs.

    Returns:
        Keras History object.
    """
    history = model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        verbose=0,
    )
    return history
