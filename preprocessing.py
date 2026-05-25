import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def get_xy(dataframe: pd.DataFrame, y_label: str, x_labels: list = None):
    """
    Extract feature matrix X and target vector y from a DataFrame.

    Args:
        dataframe: Input DataFrame.
        y_label:   Name of the target column.
        x_labels:  List of feature column names. If None, all columns
                   except y_label are used.

    Returns:
        data: Horizontally stacked (X, y) array.
        X:    Feature array shaped (n_samples, n_features).
        y:    Target array shaped (n_samples, 1).
    """
    dataframe = copy.deepcopy(dataframe)

    if x_labels is None:
        X = dataframe[[c for c in dataframe.columns if c != y_label]].values
    elif len(x_labels) == 1:
        X = dataframe[x_labels[0]].values.reshape(-1, 1)
    else:
        X = dataframe[x_labels].values

    y = dataframe[y_label].values.reshape(-1, 1)
    data = np.hstack((X, y))
    return data, X, y


def plot_feature_distributions(df: pd.DataFrame):
    """
    Scatter each feature against bike_count.
    Useful for identifying linear vs. non-linear relationships.
    """
    for label in df.columns[1:]:
        plt.scatter(df[label], df["bike_count"], alpha=0.4)
        plt.title(label)
        plt.ylabel("Bike Count at Noon")
        plt.xlabel(label)
        plt.show()
