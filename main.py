"""
Seoul Bike Sharing Demand – Regression Comparison
==================================================
Predicts noon bike rental counts using:
  1. Simple Linear Regression       (temperature only)
  2. Multivariate Linear Regression (all features)
  3. Linear Neural Network          (temperature only, baseline)
  4. Deep Neural Network            (temperature only)
  5. Deep Neural Network            (all features)

Dataset: http://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand

Usage:
    python main.py
"""

import os
import numpy as np

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

from data_loader import load_data, split_data
from preprocessing import get_xy, plot_feature_distributions
from models import (
    train_linear_regression,
    build_linear_nn,
    build_deep_nn,
    make_normalizer,
    train_model,
)
from evaluation import (
    MSE,
    plot_loss,
    plot_regression_fit,
    plot_predictions_vs_truth,
)

DATA_PATH = "Dataset/SeoulBikeData.csv"


def main():
    #1. Load & Split
    df = load_data(DATA_PATH)
    train, val, test = split_data(df)

    #2. Optional: explore feature relationships
    # plot_feature_distributions(df)

    #3. Single-feature data (temperature)
    _, x_train_temp, y_train_temp = get_xy(train, "bike_count", x_labels=["temp"])
    _, x_val_temp,   y_val_temp   = get_xy(val,   "bike_count", x_labels=["temp"])
    _, x_test_temp,  y_test_temp  = get_xy(test,  "bike_count", x_labels=["temp"])

    #4. All-feature data
    all_features = df.columns[1:].tolist()
    _, x_train_all, y_train_all = get_xy(train, "bike_count", x_labels=all_features)
    _, x_val_all,   y_val_all   = get_xy(val,   "bike_count", x_labels=all_features)
    _, x_test_all,  y_test_all  = get_xy(test,  "bike_count", x_labels=all_features)

    #5. Simple Linear Regression (temperature only)
    temp_reg = train_linear_regression(x_train_temp, y_train_temp)
    plot_regression_fit(x_train_temp, y_train_temp, temp_reg,
                        title="Linear Regression – Bikes vs Temperature")

    #6. Multivariate Linear Regression
    all_regressor = train_linear_regression(x_train_all, y_train_all)
    print(f"Multivariate Lin Reg – Validation R²: {all_regressor.score(x_val_all, y_val_all):.3f}")

    #7. Linear Neural Network (temperature only)
    temp_normalizer = make_normalizer(x_train_temp, input_shape=(1,))
    linear_nn = build_linear_nn(temp_normalizer)
    history = train_model(linear_nn, x_train_temp, y_train_temp,
                          x_val_temp, y_val_temp, epochs=1000)
    plot_loss(history, title="Linear NN – Loss")
    plot_regression_fit(x_train_temp, y_train_temp, linear_nn,
                        title="Linear NN – Bikes vs Temperature")

    #8. Deep Neural Network (temperature only)
    temp_normalizer2 = make_normalizer(x_train_temp, input_shape=(1,))
    deep_nn_temp = build_deep_nn(temp_normalizer2, input_shape=1)
    history = train_model(deep_nn_temp, x_train_temp, y_train_temp,
                          x_val_temp, y_val_temp, epochs=100)
    plot_loss(history, title="Deep NN (temp) – Loss")
    plot_regression_fit(x_train_temp, y_train_temp, deep_nn_temp,
                        title="Deep NN – Bikes vs Temperature")

    #9. Deep Neural Network (all features)
    all_normalizer = make_normalizer(x_train_all, input_shape=(x_train_all.shape[1],))
    deep_nn_all = build_deep_nn(all_normalizer, input_shape=x_train_all.shape[1])
    history = train_model(deep_nn_all, x_train_all, y_train_all,
                          x_val_all, y_val_all, epochs=100)
    plot_loss(history, title="Deep NN (all features) – Loss")

    #10. Final Evaluation: Linear Reg vs Neural Net
    y_pred_lr = all_regressor.predict(x_test_all)
    y_pred_nn = deep_nn_all.predict(x_test_all)

    print(f"\nTest MSE – Linear Regression : {MSE(y_pred_lr, y_test_all):.2f}")
    print(f"Test MSE – Neural Network    : {MSE(y_pred_nn, y_test_all):.2f}")

    plot_predictions_vs_truth(y_test_all, y_pred_lr, y_pred_nn)


if __name__ == "__main__":
    main()
