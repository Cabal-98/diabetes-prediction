# Diabetes prediction

One of my first machine learning projects: a binary classifier that predicts diabetes
from a few clinical features (age, BMI, HbA1c, blood glucose, hypertension, heart disease,
smoking history, gender).

Dataset: [Diabetes prediction dataset](https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset) from Kaggle (100,000 records), in `data/Dataset_02`.

## What the notebook does

1. One-hot encoding of `gender` and `smoking_history`.
2. Train/test split (80/20).
3. Class balancing on the training set only. Only about 8.5% of the records are positive, so I wrote a
   simple SMOTE by hand (k-nearest neighbours with a KD-tree, new points interpolated between
   neighbours, then categorical columns snapped back to valid values) followed by random undersampling
   of the negative class.
4. `RobustScaler` fitted on the training set.
5. A small dense network in Keras (64 → 32 → 1, ReLU/sigmoid, Adam, binary cross-entropy),
   trained with 10 different seeds, compared with a logistic regression baseline.

## A note on the results

The first version of this notebook reported a mean test accuracy of about 92% for the network and
88% for logistic regression. Looking at it again later I found that those numbers were too optimistic,
because of data leakage:

- the test slice overlapped with the training slice (an indexing mistake in `shuffle_split`);
- SMOTE was applied before the split, so synthetic points built from training records ended up in the test set;
- the scaler was fitted again on the test set instead of reusing the one fitted on the training set;
- the original positive records were duplicated by the SMOTE function.

These are fixed now: the split happens first, balancing touches only the training data and the
test set contains only real records (undersampled to the same class ratio, so accuracy stays meaningful).

Results after the fix (mean test accuracy over 10 seeds, about 3,500 test records each):

| model | before the fix | after the fix |
|---|---|---|
| dense network | 92.5% | 86.9% |
| logistic regression | 88.1% | 88.4% |

The network lost more than 5 points once the leakage was removed, and now it does not beat the
logistic regression baseline. On a small tabular dataset like this one a simple linear model is
hard to beat. Accuracy is also not the best metric for a medical screening problem, where missing a
positive costs more than a false alarm: recall and precision would be the next thing to look at.

The notebook is saved with the outputs of a full run (on GPU, so the numbers can change slightly
from run to run), including the training curves of every seed.

## Running it

```bash
pip install numpy pandas scikit-learn scipy matplotlib seaborn tensorflow jupyter
jupyter notebook Diabetes_prediction.ipynb
```
