# Seoul Bike Sharing Demand – Regression 

A regression project predicting noon-time bike rental counts in Seoul using weather data.
Compares classical linear regression against neural networks with increasing complexity.

## Models Compared

| Model | Features |
|---|---|
| Simple Linear Regression | Temperature only |
| Multivariate Linear Regression | All features |
| Linear Neural Network | Temperature only (baseline) |
| Deep Neural Network (3 hidden layers) | Temperature only |
| Deep Neural Network (3 hidden layers) | All features |

## Tech Stack

- Python 3.x
- scikit-learn
- TensorFlow / Keras
- NumPy, pandas, matplotlib

## Getting Started

```bash
git clone https://github.com/deinname/bike-demand-regression.git
cd bike-demand-regression
pip install -r requirements.txt
```

Download the dataset from [UCI](http://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand) and place `SeoulBikeData.csv` in the `Dataset/` folder.

```bash
python main.py
```

## Project Structure

```
bike-demand-regression/
│
├── main.py            # Entry point – runs all models in sequence
├── data_loader.py     # Load dataset, rename columns, train/val/test split
├── preprocessing.py   # Feature extraction (get_xy), EDA scatter plots
├── models.py          # Linear regression, linear NN, deep NN, normalizer
├── evaluation.py      # MSE, loss curves, predicted vs. true scatter plot
├── requirements.txt
└── Dataset/
    └── SeoulBikeData.csv
```

## Key Concepts

- **Noon filtering** – only midday snapshots are used to reduce time-of-day noise
- **Keras Normalization layer** – scales inputs as part of the model graph
- **MSE** – Mean Squared Error used as the regression loss and evaluation metric
- **Predicted vs. True plot** – points close to the diagonal indicate accurate predictions
