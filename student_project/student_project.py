# student_project/student_project.py
"""
Student starter (broken by design) for CS4100/5100 Phase 1.
This file is intentionally TODO-heavy. Students must implement the functions
below to pass the tests.

Design goals:
- Clear error messages (NotImplementedError) instead of silent wrong types.
- Helpful guidance in docstrings about expected behavior.
- Safe to import (no heavy compute at import time).
"""

from pathlib import Path
import os
import pandas as pd
import numpy as np
from collections import Counter

# -------------------------
# Section A: Data Loading
# -------------------------
def load_data(path=None):
    """
    Load the student dataset.

    Behavior expected by autograder / tests:
    - If path is None:
        prefer "student-mat-mini.csv" in repo root (fast), else
        prefer "datasets/student-mat-mini.csv", else
        fall back to "datasets/student-mat.csv" or "student-mat.csv".
    - Return: pandas.DataFrame

    NOTE TO STUDENTS: Implement this to read CSV using the correct separator
    (UCI full dataset uses ';'). If you don't have the full dataset locally,
    run the provided generator script to create the mini CSV.

    Currently this function is left as a TODO for you to implement.
    """
    # Helpful explicit error rather than returning None
    # Students should implement the loading logic described above.
    
    # If no path is provided, try file names in order and use the first one that exists.
    if path is None:
        possible_files = [
            "datasets/student-mat-mini.csv",
            "student-mat-mini.csv",
            "../datasets/student-mat-mini.csv",
            "datasets/student-mat.csv",
        ]
        for file_name in possible_files:
            if os.path.exists(file_name):
                path = file_name
                break
        if path is None:
            raise FileNotFoundError("Couldn't find any of the expected CSV files." )

    # Peek at the first few lines to determine the separator
    with open(path, 'r') as f:
        first_line = f.readline()
    separator = ";" if ";" in first_line else ","

    # Read the file with the right separator and return the DataFrame
    df = pd.read_csv(path, sep=separator)
    return df

# -------------------------
# Section B: Exploratory / Preprocessing helpers
# -------------------------
def summary_stats():
    """
    Return a dictionary of summary statistics, e.g.:
        {"mean_G3": ..., "median_absences": ...}

    TODO: implement using load_data().
    """
    df = load_data()
    stats = { "mean_G3": df["G3"].mean(), "median_absences": df["absences"].median() }
    return stats


def compute_correlations():
    """
    Compute and return a pandas DataFrame of correlations (df.corr()) for numeric columns.

    TODO: implement using load_data().
    """
    df = load_data()
    return df.corr(numeric_only=True)


def preprocess_data(df):
    """
    Preprocess the provided DataFrame and return a processed DataFrame ready for modeling.

    Expected contract (must meet autograder checks):
    - Create target column 'at_risk' as: (df['G3'] < 10).astype(int)
    - Drop grade columns (G1, G2, G3) from the feature matrix to avoid leakage
    - Encode categorical variables (one-hot or similar) so NO object dtypes remain
    - Impute missing values
    - Scale numeric columns to [0,1] range
    - Return a pandas DataFrame that includes 'at_risk' and only numeric columns otherwise

    NOTE: Tests assert target is exactly (G3 < 10) and will fail if you change it.
    """
    # Build the targer from original grades
    target = (df['G3'] < 10).astype(int)

    # Drop grade columns to avoid giving away the answer
    columns_to_drop = ["G1", "G2", "G3", "at_risk"]
    student_info = df.drop(columns=columns_to_drop, errors="ignore").copy()

    # Fill missing values column by column
    # Numbers columns (age, absences,etc): fill with median
    numbers_cols = student_info.select_dtypes(include="number").columns
    for col in numbers_cols:
        median_value = student_info[col].median()
        student_info[col] = student_info[col].fillna(median_value)

    # Text columns (school, sex, etc): fill with mode
    text_cols = student_info.select_dtypes(exclude="number").columns
    for col in text_cols:
        mode_value = student_info[col].mode()[0]
        student_info[col] = student_info[col].fillna(mode_value)

    # Text columns to 0/1 encoding (one-hot) columns. dtype will be numeric after this step.
    student_info = pd.get_dummies(student_info, dtype=int)

    # min-max scaling: (value - min) / (max - min)
    student_info = student_info.astype(float) 
    for col in student_info.columns:
        col_min = student_info[col].min()
        col_max = student_info[col].max()
        if col_max > col_min:
            student_info[col] = (student_info[col] - col_min) / (col_max - col_min)
        else:
            student_info[col] = 0.0  # A column with one value can be set to 0
    # Put the target back and return the processed DataFrame
    student_info["at_risk"] = target.values
    return student_info

# -------------------------
# Section B: Gradient Boosting Pipeline (Broken starter)
# -------------------------
def train_gb_pipeline(X_train=None, y_train=None):
    """
    Build and fit a sklearn Pipeline that includes:
      ("preprocessor", ColumnTransformer(...)) and ("classifier", GradientBoostingClassifier)

    - Must return a fitted sklearn-like pipeline with .predict() and preferably .predict_proba()
    - Tests expect a named step "preprocessor" to exist (if you return a Pipeline)

    TODO: implement. The starter returns an unfitted pipeline / raises if sklearn is missing.
    """
    # Sklearn tools needed.
    from sklearn.pipeline import Pipeline
    from sklearn.compose import ColumnTransformer, make_column_selector
    from sklearn.preprocessing import MinMaxScaler
    from sklearn.ensemble import GradientBoostingClassifier

    #  the preprocessor.
    # It scales every number column to the range 0 to 1.
    # It learns the min and max from the training data only.
    preprocessor = ColumnTransformer(
        [("scale", MinMaxScaler(), make_column_selector(dtype_include=np.number))]
    )

    # The classifier.
    # Gradient Boosting builds many small trees one after another,
    # and each new tree tries to fix the mistakes of the earlier ones.
    classifier = GradientBoostingClassifier(
        n_estimators=100,   # build 100 small trees
        learning_rate=0.1, 
        max_depth=2,
        random_state=42,   # fixed seed so results repeat
    )

    # Chain the two steps together. Data goes through preprocessor first, then into classifier.
    model = Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])

    # Train the pipeline if data is provided.
    if X_train is not None and y_train is not None:
        model.fit(X_train, y_train)

    return model    


# -------------------------
# Section C: Random Forest (From Scratch) skeleton
# -------------------------
def entropy(y):
    """
    How 'mixed up' a group of labels is.
    0 = all the same label (pure). 1 = perfectly 50/50 mix.
    Using shannon entropy formula: -sum(p * log2(p)) over all unique labels (Ch19.3)
    """
    if len(y) == 0:
        return 0.0
    total = 0.0
    for label in np.unique(y):
        p = np.sum(y == label) / len(y)
        total -= p * np.log2(p)
    return total


def majority_label(y):
    """Return the most common label in y (used for leaves of the tree)."""
    if len(y) == 0:
        return 0
    count_ones = np.sum(y == 1)   # counting ("at risk")
    count_zeros = len(y) - count_ones
    if count_ones > count_zeros:
        return 1
    return 0


class DecisionTree:
    def __init__(self, max_depth=None):
        """
        Simple DecisionTree skeleton. Students may implement any reasonable tree
        representation (tuple/dict/class with 'predict' method).
        """
        self.max_depth = max_depth
        self.tree = None

    def fit(self, X, y):
        """Student: implement recursive split building and store in self.tree"""
        X = np.array(X, dtype=float)
        y = np.array(y)
        self.tree = self._build(X, y, depth=0)
        return self

    def search_for_split(self, X, y):
        """Try every feature and threshold; return the one with the best information gain."""
        start_entropy = entropy(y)
        best_score = 0.0
        best_column = None
        best_cutoff = None

        for current_column in range(X.shape[1]):
            # Try each different value in this column as a possible cutoff.
            for cutoff in np.unique(X[:, current_column]):
                left_rows = X[:, current_column] <= cutoff
                right_rows = X[:, current_column] > cutoff 
                if left_rows.sum() == 0 or right_rows.sum() == 0:
                    continue

                # Weighted average entropy of the two groups after the split.
                total_rows = len(y)
                split_entropy = (left_rows.sum() / total_rows) * entropy(y[left_rows]) \
                              + (right_rows.sum() / total_rows) * entropy(y[right_rows])

                gain = start_entropy - split_entropy   # information gain
                if gain > best_score:
                    best_score = gain
                    best_column = current_column
                    best_cutoff = cutoff
        return best_column, best_cutoff

    def _build(self, X, y, depth):
        """
        Builds one piece of the tree and return it.
        A piece is either a leaf (the end of a branch):  {"leaf": 0 or 1}
        or a question with two branches:  {"feature":..., "threshold":..., "left":..., "right":...}
        """
        # The answer provided by this leaf if splitting stops here. This is the majority label of the current group.
        leaf_answer = majority_label(y)

        # The stop rules decides if splitting should stop here and return a leaf instead of a question.
        all_same_label = len(np.unique(y)) == 1
        too_few_rows = len(y) < 2
        too_deep = False
        if self.max_depth is not None and depth >= self.max_depth:
            too_deep = True

        if all_same_label or too_few_rows or too_deep:
            return {"leaf": leaf_answer}

        # Otherwise, find the best yes/no question to ask.
        best_column, best_cutoff = self.search_for_split(X, y)

        if best_column is None:
            return {"leaf": leaf_answer}

        # Use the question to split the students into two groups.
        goes_left = X[:, best_column] <= best_cutoff    # answer = yes
        goes_right = X[:, best_column] > best_cutoff    # answer = no

        # Build each branch recursively.
        left_branch = self._build(X[goes_left], y[goes_left], depth + 1)
        right_branch = self._build(X[goes_right], y[goes_right], depth + 1)

        # Save the question and its two branches.
        return {
            "feature": best_column,
            "threshold": best_cutoff,
            "left": left_branch,
            "right": right_branch,
        }    

    def _predict_one(self, row):
        """Walk down the tree for a single row until a leaf is reached."""
        node = self.tree
        while "leaf" not in node:
            if row[node["feature"]] <= node["threshold"]:
                node = node["left"]
            else:
                node = node["right"]
        return node["leaf"]
    
    def predict(self, X):
        """Student: implement prediction traversal using self.tree"""
        X = np.array(X, dtype=float)
        answers = []
        for row in X:    # one answer per row
            answers.append(self._predict_one(row))
        return np.array(answers)

class RandomForest:
    def __init__(self, n_estimators=10, max_depth=None, sample_size=None, random_state=42):
        """
        RandomForest skeleton (bagging). Students must implement fit/predict.
        The autograder expects:
         - fit(X, y): populates self.trees (list of DecisionTree instances)
         - predict(X): returns a list/array of labels (same length as X)
        """
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        """Student: implement bagging + DecisionTree training"""
        X = np.array(X, dtype=float)
        y = np.array(y)
        seeded_random = np.random.RandomState(self.random_state) 
        total_rows = len(X)
        size = self.sample_size if self.sample_size is not None else total_rows

        self.trees = []
        for tree_number in range(self.n_estimators):
            # Draw random students from the training data
            # and puts them back after they are drawn (bootstrap sampling)
            # The same row can be picked more than once.
            picked_rows = seeded_random.randint(0, total_rows, size=size)
            tree = DecisionTree(max_depth=self.max_depth)
            tree.fit(X[picked_rows], y[picked_rows])
            self.trees.append(tree)
        return self

    def predict_proba(self, X):
        """Share of trees that vote 'at risk' (a number between 0 and 1)."""
        X = np.array(X, dtype=float)
        total_votes = np.zeros(len(X))
        for tree in self.trees:
            total_votes = total_votes + tree.predict(X) 
        return total_votes / len(self.trees)  

    def predict(self, X):
        """Student: implement majority-vote across self.trees"""
        return (self.predict_proba(X) >= 0.5).astype(int)