"""
Phase 2: Implementing the following extensions:
Feature selection: keep only the most useful columns
Stacking: a "boss" model combines other models
Online learning : students arrive over time
  
One train/test split of 395 students can be lucky or unlucky, so the split is repeated 10 times
(with a different random seed each time) and the scores are averaged.
 
Run it using: python phase2.py
"""
 
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
 
# Code from Phase 1
from student_project.student_project import (
    load_data, preprocess_data, train_gb_pipeline, RandomForest,
)
 
FULL_DATA = "datasets/student-mat.csv"
SEED = 42
N_REPEATS = 10  # how many different train/test splits to try (to average out luck)
 
# helper functions
def get_data():
    """This function loads the full dataset, cleans it, and splits it into inputs (X) and answers (y)."""
    df = load_data(FULL_DATA)
    processed = preprocess_data(df)
    X = processed.drop(columns=["at_risk"])
    y = processed["at_risk"].values
    return X, y
 
 
def make_split(X, y, repeat_number):
    """Split into 70% training and 30% testing. A new repeat_number gives a new split."""
    return train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEED + repeat_number)
 
 
def make_forest():
    """Random Forest"""
    return RandomForest(n_estimators=15, max_depth=4, random_state=SEED)
 
 
def make_logistic():
    """This is a logistic regression model that is trained to predict "at risk" (1) or "safe" (0)
    The 'balanced' makes it focus on the at-risk students since there are less of them."""
    return LogisticRegression(max_iter=1000, class_weight="balanced")
 
 
def average(numbers):
    """Average a list of numbers."""
    return round(np.mean(numbers), 3)
 
 
def score_columns(X_train, y_train):
    """
    This function assigns a score to every column for how much it contributes 
    to predicting "at risk" (mutual information).
    The random_state is fixed so that the scores are the same every time this function is called.
    """
    return mutual_info_classif(X_train, y_train, random_state=SEED)
 
 
# Feature selection
def run_feature_selection(X, y):
    print("\n FEATURE SELECTION ")
 
    # How many columns to keep.
    columns_to_keep = [10, 20, 30, "all"]
    rows = []
 
    for k in columns_to_keep:
        # Empty lists to collect the scores from each of the 10 splits.
        gb_f1_scores = []       # F1 for Gradient Boosting, one number per split
        gb_auc_scores = []      # AUC for Gradient Boosting
        rf_f1_scores = []       # F1 for the Random Forest
        rf_auc_scores = []      # AUC for the Random Forest

        for repeat in range(N_REPEATS):
            X_train, X_test, y_train, y_test = make_split(X, y, repeat)

            # Keep only the k best columns.
            # Chosen using the training data.
            if k != "all":
                selector = SelectKBest(score_columns, k=k)
                selector.fit(X_train, y_train)
                X_train = pd.DataFrame(selector.transform(X_train))
                X_test = pd.DataFrame(selector.transform(X_test))

            # Gradient Boosting
            gb = train_gb_pipeline(X_train, y_train)
            gb_chance = gb.predict_proba(X_test)[:, 1]
            gb_f1_scores.append(f1_score(y_test, gb.predict(X_test), zero_division=0))
            gb_auc_scores.append(roc_auc_score(y_test, gb_chance))

            # Random Forest
            rf = make_forest()
            rf.fit(X_train, y_train)
            rf_chance = rf.predict_proba(X_test)
            rf_f1_scores.append(f1_score(y_test, rf.predict(X_test), zero_division=0))
            rf_auc_scores.append(roc_auc_score(y_test, rf_chance))

        # Adds one row per model to the table.
        rows.append([k, "Gradient Boosting", average(gb_f1_scores), average(gb_auc_scores)])
        rows.append([k, "Random Forest (scratch)", average(rf_f1_scores), average(rf_auc_scores)])
    table = pd.DataFrame(rows, columns=["features_kept", "model", "F1", "AUC"])
    print(table.to_string(index=False))
    return table
 
 
# Extension 2: Stacking
def get_base_guesses(X_train, y_train, X_test):
    """
    Train the 3 models on the training data. Then return their guesses
    (the chances that each student is at risk) for X_test as a table:
    column 0 is gradient boosting, column 1 is random forest and
    column 2 is logistic regression.
    """
    gb = train_gb_pipeline(X_train, y_train)
    rf = make_forest()
    rf.fit(X_train, y_train)
    lr = make_logistic()
    lr.fit(X_train, y_train)
 
    guesses = np.zeros((len(X_test), 3))
    guesses[:, 0] = gb.predict_proba(X_test)[:, 1]
    guesses[:, 1] = rf.predict_proba(X_test)
    guesses[:, 2] = lr.predict_proba(X_test)[:, 1]
    return guesses
 
 
def stack_models(X_train, y_train, X_test):
    """
    Stacking bysplitting the training students into 4 parts. For each part, train the 3
    models on the other 3 parts and let them guess the part they didn't see. 
    Putting all the honest guesses together in one table then training a boss model 
    to learn how much trust to have in each of the 3 models.
    Finally, train the 3 models on ALL the training students, get guesses for
    the test students, and have the boss combine them.
    """
    X_train = X_train.reset_index(drop=True)
    number_of_students = len(X_train)
 
    # Training students are split into 4 parts. Each student is assigned to a part randomly.
    random_generator = np.random.RandomState(SEED)
    shuffled_order = random_generator.permutation(number_of_students)
    part_of_student = np.zeros(number_of_students, dtype=int)
    for position in range(number_of_students):
        student = shuffled_order[position]
        part_of_student[student] = position % 4
 
    # Collects the honest guesses
    honest_guesses = np.zeros((number_of_students, 3))
    for part in range(4):
        held_out = np.where(part_of_student == part)[0]
        used_for_training = np.where(part_of_student != part)[0]
        honest_guesses[held_out] = get_base_guesses(
            X_train.iloc[used_for_training], y_train[used_for_training],
            X_train.iloc[held_out])
 
    # The boss model trained on the honest guesses.
    boss = make_logistic()
    boss.fit(honest_guesses, y_train)
 
    # Collects guesses for the test students and let the boss decide.
    test_guesses = get_base_guesses(X_train, y_train, X_test)
    boss_chance = boss.predict_proba(test_guesses)[:, 1]
    return boss_chance, test_guesses
 
 
def run_stacking(X, y):
    print("\n STACKING")
 
    # Lists to collect scores from each of the 10 splits.
    # model's order: Gradient Boosting, Random Forest, Logistic Regression, Stacked
    model_names = ["Gradient Boosting", "Random Forest (scratch)", "Logistic Regression", "STACKED (boss of the 3)"]
    f1_lists = [[], [], [], []]
    auc_lists = [[], [], [], []]
    acc_lists = [[], [], [], []]
 
    for repeat in range(N_REPEATS):
        X_train, X_test, y_train, y_test = make_split(X, y, repeat)
        boss_chance, base_guesses = stack_models(X_train, y_train, X_test)
 
        # Scores the 3 base models.
        for i in range(3):
            chance = base_guesses[:, i]
            predicted = (chance >= 0.5).astype(int)
            f1_lists[i].append(f1_score(y_test, predicted, zero_division=0))
            auc_lists[i].append(roc_auc_score(y_test, chance))
            acc_lists[i].append(accuracy_score(y_test, predicted))
 
        # Scores the stacked model.
        boss_predicted = (boss_chance >= 0.5).astype(int)
        f1_lists[3].append(f1_score(y_test, boss_predicted, zero_division=0))
        auc_lists[3].append(roc_auc_score(y_test, boss_chance))
        acc_lists[3].append(accuracy_score(y_test, boss_predicted))
 
    rows = []
    for i in range(4):
        rows.append([model_names[i], average(f1_lists[i]), average(auc_lists[i]), average(acc_lists[i])])
    table = pd.DataFrame(rows, columns=["model", "F1", "AUC", "Acc"])
    print(table.to_string(index=False))
    return table
 
 
# Online learning
def weighted_majority(expert_votes, y_stream):
    """
    Weighted Majority (reference to CH 19.8).
     Every expert starts with a weight of 1. For each new student, 
     the experts vote and the votes are added up using the weights. Then the true answer is revealed. 
     Every expert that was wrong has weight cut in half, so unreliable experts slowly loses their say/power.
    expert_votes has one row per student and one column per expert (0 or 1).
    """
    number_of_experts = expert_votes.shape[1]
    weights = np.ones(number_of_experts)
    predictions = []
 
    for i in range(len(y_stream)):
        votes = expert_votes[i] 
 
        weight_for_at_risk = weights[votes == 1].sum()
        weight_for_safe = weights[votes == 0].sum() 
        if weight_for_at_risk >= weight_for_safe:
            predictions.append(1)
        else:
            predictions.append(0)
 
        # True answer revealed, the weight of wrong experts shrinks.
        for e in range(number_of_experts):
            if votes[e] != y_stream[i]:
                weights[e] = weights[e] * 0.5
        weights = weights / weights.sum()
 
    return np.array(predictions), weights
 
 
def train_three_models(X, y):
    """Trains the Gradient Boosting, Random Forest and Logistic Regression models."""
    gb = train_gb_pipeline(X, y)
    rf = make_forest()
    rf.fit(X, y)
    lr = make_logistic()
    lr.fit(X, y)
    return gb, rf, lr
 
 
def one_online_run(X, y, seed, f1_results, acc_results):
    """
    Simulate students arrive over time.
    The first 40% of the students are known at the start (the "base" data).
    The other 60% arrive in 6 equal batches. For every batch models are asked 
    to predict the new students before the answers are revealed.
    The scores are added to f1_results and acc_results.
    """
    # Shuffle students
    random_generator = np.random.RandomState(seed)
    order = random_generator.permutation(len(y))
    X = X.iloc[order].reset_index(drop=True)
    y = y[order]
 
    # Split into starting data and the students who arrive later
    n_base = int(0.4 * len(y))
    X_base = X.iloc[:n_base]
    y_base = y[:n_base]
    X_stream = X.iloc[n_base:].reset_index(drop=True)
    y_stream = y[n_base:]
    batches = np.array_split(np.arange(len(y_stream)), 6)
 
    # "static" approach where train once on the starting data and never updates
    static_gb, static_rf, static_lr = train_three_models(X_base, y_base)
    static_gb_guess = static_gb.predict(X_stream)
    static_rf_guess = static_rf.predict(X_stream)
    static_lr_guess = static_lr.predict(X_stream)
 
    # "retrained" approach where its retrain on everything seen after each batch
    gb, rf, lr = static_gb, static_rf, static_lr
    X_seen = X_base
    y_seen = y_base
    retrain_gb_guess = []
    retrain_rf_guess = []
    retrain_lr_guess = []
 
    for batch in batches:
        X_batch = X_stream.iloc[batch]
        y_batch = y_stream[batch]
 
        # predict the new batch (answer is still hidden).
        retrain_gb_guess.extend(gb.predict(X_batch))
        retrain_rf_guess.extend(rf.predict(X_batch))
        retrain_lr_guess.extend(lr.predict(X_batch))
 
        # Answers revealed, this batch is added to what is known and retrain.
        X_seen = pd.concat([X_seen, X_batch])
        y_seen = np.concatenate([y_seen, y_batch])
        gb, rf, lr = train_three_models(X_seen, y_seen)
 
    # Weighted Majority approach over the 3 static models
    votes = np.zeros((len(y_stream), 3))
    votes[:, 0] = static_gb_guess
    votes[:, 1] = static_rf_guess
    votes[:, 2] = static_lr_guess
    wm_guess, final_weights = weighted_majority(votes, y_stream)
 
    # Saves the scores of every approach for this run.
    all_guesses = {
        "GB static (never updated)": static_gb_guess,
        "GB retrained each batch": np.array(retrain_gb_guess),
        "RF static (never updated)": static_rf_guess,
        "RF retrained each batch": np.array(retrain_rf_guess),
        "LR static (never updated)": static_lr_guess,
        "LR retrained each batch": np.array(retrain_lr_guess),
        "Weighted Majority of static GB/RF/LR": wm_guess,
    }
    for name in all_guesses:
        guess = all_guesses[name]
        f1_results[name].append(f1_score(y_stream, guess, zero_division=0))
        acc_results[name].append(accuracy_score(y_stream, guess))
 
    return final_weights
 
 
def run_online(X, y):
    print("\n  ONLINE LEARNING")
 
    strategy_names = [
        "GB static (never updated)", "GB retrained each batch",
        "RF static (never updated)", "RF retrained each batch",
        "LR static (never updated)", "LR retrained each batch",
        "Weighted Majority of static GB/RF/LR",
    ]
    # empty list to collect scores from each of the 10 shuffles.
    f1_results = {}
    acc_results = {}
    for name in strategy_names:
        f1_results[name] = []
        acc_results[name] = []
 
    all_weights = []
    for run in range(N_REPEATS):
        weights = one_online_run(X, y, SEED + run, f1_results, acc_results)
        all_weights.append(weights)
 
    rows = []
    for name in strategy_names:
        rows.append([name, average(f1_results[name]), average(acc_results[name])])
    table = pd.DataFrame(rows, columns=["strategy", "F1", "Acc"])
    print(table.to_string(index=False))
    print("Average final Weighted-Majority weights [GB, RF, LR]:",
          np.round(np.mean(all_weights, axis=0), 3))
    return table
 

if __name__ == "__main__":
    X, y = get_data()
    print("Full dataset:", X.shape, " share of at-risk students:", round(y.mean(), 3))
 
    table1 = run_feature_selection(X, y)
    table2 = run_stacking(X, y)
    table3 = run_online(X, y)
 
    # Save tables
    table1.to_csv("results_feature_selection.csv", index=False)
    table2.to_csv("results_stacking.csv", index=False)
    table3.to_csv("results_online.csv", index=False)
    print("\nSaved all data tables")