# Task 3 - Decision Tree Classifier

This project builds a Decision Tree model to predict whether a customer will
subscribe to a product, using the Bank Marketing dataset (UCI ML Repository).

## What it does
1. Loads the dataset (`bank.csv`)
2. Checks for missing values
3. Encodes categorical columns (job, marital, education, etc.) into numbers
4. Splits data into training (80%) and testing (20%) sets
5. Trains a **Decision Tree Classifier**
6. Evaluates the model:
   - Accuracy score
   - Classification report (precision, recall, f1-score)
   - Confusion matrix
7. Shows **feature importance** - which factors matter most for prediction
8. Visualizes the full decision tree

## Files
- `decision_tree_classifier.py` - main script
- `bank.csv` - dataset
- `confusion_matrix.png`
- `feature_importance.png`
- `decision_tree.png`

## How to run
```
pip install pandas matplotlib seaborn scikit-learn
python decision_tree_classifier.py
```

## Result
The model achieved an accuracy of around 70-75% in predicting whether a
customer will say "yes" or "no" to subscribing.
