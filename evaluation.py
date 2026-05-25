import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf


def MSE(y_pred: np.ndarray, y_real: np.ndarray) -> float:
    """
    Compute Mean Squared Error between predictions and ground truth.

    Args:
        y_pred: Predicted values.
        y_real: True values.

    Returns:
        Scalar MSE value.
    """
    return float(np.square(y_pred - y_real).mean())


def plot_loss(history, title: str = "Training & Validation Loss"):
    """
    Plot MSE loss curves for training and validation sets.

    Args:
        history: Keras History object returned by model.fit().
        title:   Plot title.
    """
    plt.plot(history.history["loss"], label="train loss")
    plt.plot(history.history["val_loss"], label="val loss")
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.legend()
    plt.grid(True)
    plt.show()


def plot_regression_fit(x_train, y_train, model, x_range=(-20, 40),
                        title: str = "Bikes vs Temperature"):
    """
    Scatter training data and overlay the model's predicted curve.
    Intended for single-feature (temperature) models.

    Args:
        x_train:  Training feature values.
        y_train:  Training target values.
        model:    Fitted model with a .predict() method.
        x_range:  (min, max) range for the prediction line.
        title:    Plot title.
    """
    plt.scatter(x_train, y_train, label="Training Data", color="blue", alpha=0.5)
    x = tf.linspace(x_range[0], x_range[1], 100)
    plt.plot(x, model.predict(np.array(x).reshape(-1, 1)),
             label="Model Fit", color="red", linewidth=2)
    plt.title(title)
    plt.ylabel("Number of Bikes")
    plt.xlabel("Temperature (°C)")
    plt.legend()
    plt.show()


def plot_predictions_vs_truth(y_test, y_pred_lr, y_pred_nn, lims=(0, 1800)):
    """
    Scatter plot of true vs. predicted values for both models side by side.
    Points close to the diagonal red line indicate accurate predictions.

    Args:
        y_test:     Ground truth test values.
        y_pred_lr:  Linear regression predictions.
        y_pred_nn:  Neural network predictions.
        lims:       Axis limits (min, max).
    """
    ax = plt.axes(aspect="equal")
    plt.scatter(y_test, y_pred_lr, label="Linear Regression", alpha=0.5)
    plt.scatter(y_test, y_pred_nn, label="Neural Network", alpha=0.5)
    plt.xlabel("True Values")
    plt.ylabel("Predictions")
    plt.xlim(lims)
    plt.ylim(lims)
    plt.legend()
    plt.plot(lims, lims, c="red", label="Perfect Fit")
    plt.title("Predicted vs. True Bike Count")
    plt.show()
