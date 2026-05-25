import numpy as np
import pandas as pd

# Source: http://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand
DATASET_COLS = ["bike_count", "hour", "temp", "humidity", "wind",
                "visibility", "dew_pt_temp", "radiation", "rain", "snow", "functional"]

DROP_COLS    = ["Date", "Holiday", "Seasons"]
UNUSED_COLS  = ["wind", "visibility", "functional"]


def load_data(filepath: str) -> pd.DataFrame:
    """
    Load the Seoul Bike Sharing dataset, rename columns, encode 'functional',
    filter to noon observations only, and drop low-signal features.

    Args:
        filepath: Path to SeoulBikeData.csv

    Returns:
        Cleaned DataFrame ready for modelling.
    """
    df = pd.read_csv(filepath, encoding="unicode_escape").drop(DROP_COLS, axis=1)
    df.columns = DATASET_COLS
    df["functional"] = (df["functional"] == "Yes").astype(int)

    # Keep only noon snapshots to reduce time-of-day noise
    df = df[df["hour"] == 12].drop("hour", axis=1)

    # Drop features with low predictive signal (from EDA)
    df = df.drop(UNUSED_COLS, axis=1)
    return df


def split_data(df: pd.DataFrame, split=(0.6, 0.8), random_state=42):
    """
    Randomly shuffle and split DataFrame into train, validation, and test sets.
    Default ratio: 60% / 20% / 20%.
    """
    shuffled = df.sample(frac=1, random_state=random_state)
    n = len(shuffled)
    train = shuffled.iloc[:int(split[0] * n)]
    valid = shuffled.iloc[int(split[0] * n):int(split[1] * n)]
    test  = shuffled.iloc[int(split[1] * n):]
    return train, valid, test
