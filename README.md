# Identifying At-Risk Students Report

**Author: Tamiyoo Desir** 

## Overview

To aid educators, a model is built to identify failing students early so that teachers can spend their time where it matters the most, helping students. For this project, a student would be labeled "at-risk" if their final grade (G3) is below 10 out of a total score of 20. Based on the data, 130 out of 395 students (~33%) are at risk.

For Phase 1 of this project, I put my focus on cleaning the data and training two models: a Gradient Boosting model from the scikit-learn library and a Random Forest model made from scratch utilizing decision trees.

For Phase 2, I built off Phase 1's model and added improvements by implementing the following extensions:

- A **Feature Selection** extension that used only the most useful columns of data.
- A **Stacking** extension that trained a boss model that combines several models.
- An **Online Learning** extension that keeps learning as new students arrive over time.

The dataset utilized came from what was provided in `student-mat.csv`, where each row represented one student while the columns include information like age, family background, study time, past failures, free time, alcohol use, absences, and three grades (G1, G2, G3). The grades were removed from the model inputs to avoid data leakage.

## Data Preparation

I created the target first (`at_risk = 1` if G3 is below 10, otherwise 0), then removed G1, G2, and G3 so the models could not see the answer. Missing numbers are filled with the column median and missing text with the most common value. Text columns were converted to 0/1 columns using one-hot encoding, which turned the 30 input columns into 56. Finally, every column was scaled to the range 0 to 1 so that columns with large values, like absences, didn't overpower columns with small values, like age.

## Models

- **Decision Tree (written from scratch):** asks yes/no questions about the data and chooses each question by information gain, which measures how much a question reduces the mix of at-risk and not-at-risk students (19.3).
- **Random Forest (written from scratch):** builds many trees, each trained on a bootstrap sample (students drawn at random with replacement), and predicts by majority vote. Phase 2 used 15 trees with a maximum depth of 4.
- **Gradient Boosting (scikit-learn):** builds small trees one after another, each one focusing on the mistakes of the earlier trees (100 trees, depth 2, learning rate 0.1).
- **Logistic Regression (scikit-learn):** weights each column, adds them up, and turns the total into a chance between 0 and 1. The "balanced" setting makes it pay extra attention to at-risk students, who are the smaller group.

## Evaluation

About 67% of students are not at risk, so a model that always predicts "not at risk" would be 67% accurate while catching no one. So, I reported F1 (how well the model finds at-risk students without too many false alarms) and AUC (how well it ranks at-risk students above safe ones; 0.5 is a coin flip and 1 is perfect), along with accuracy. Since one split of 395 students can be lucky or unlucky, I split the data 70% training and 30% testing ten times with different random seeds (42 to 51), kept the at-risk share the same in each split, and averaged the scores. Models were trained on the training students only and scored on the test students only.

## Feature Selection

After the encoding is done, the data contains 56 columns. Some columns aid in predicting risk and some are just fluff. Feature selection keeps only the best columns, which could make a model simpler, faster, and less likely to just memorize the training students instead of actually learning real patterns.

### Implementation

Each column is scored by how much it informs me about "at-risk" by using mutual information, a method that is much like the information gain used by decision trees. The random seed is fixed so the scores are the same every time. The top 10, 20, or 30 columns were kept. I also tried keeping all 56 (the Phase 1 setup) for comparison purposes. The columns were chosen using the training students only, since looking at the test students would have been cheating. Finally, both Gradient Boosting and Random Forest were trained on each version.

### Results

| Columns kept | Gradient Boosting F1 | Gradient Boosting AUC | Forest F1 | Forest AUC |
|---|---|---|---|---|
| 10 | 0.387 | 0.640 | 0.364 | 0.641 |
| 20 | 0.420 | 0.659 | 0.376 | 0.665 |
| 30 | 0.377 | 0.658 | 0.348 | 0.674 |
| All 56 (Phase 1) | 0.418 | 0.675 | 0.374 | 0.689 |

With 20 columns, F1 was about the same as with all 56 (Gradient Boosting 0.420 vs 0.418, Forest 0.376 vs 0.374), while the AUC was a little lower (0.659 vs 0.675 and 0.665 vs 0.689). With 10 or 30 columns, the results were worse for both models. Since 30 was worse than 20, which columns get kept matters, and the smallest changes can affect the score.

In conclusion, feature selection does provide a simpler model with similar quality, but there is no clear improvement. The differences are minor and could be due to chance.

## Stacking (Chapter 19.8.3)

Different models can make different mistakes. Stacking trains several different models and then trains one more model (the boss) that learns how much to trust each one, similar to asking three advisors for their opinion and figuring out over time who is usually right.

### Implementation

Three models were used (Gradient Boosting, Random Forest, and Logistic Regression), with a Logistic Regression as the boss. The training students were first split into 4 parts. For each part, the three models trained on the other 3 parts and then guessed on the part they hadn't seen, making the guesses "honest" because none of the models ever saw those students. This was an important step because if the boss had learned from guesses on students the models had already memorized, the guesses would look too good, and the boss would put too much trust in the models. These guesses were then placed into a table (one column per model), and the boss was trained on it along with the true answers. The three models were then trained again on all the training students before their guesses for the test students were gathered. Finally, the boss combined the guesses into the final answer.

### Results

| Model | F1 | AUC | Accuracy |
|---|---|---|---|
| Gradient Boosting | 0.418 | 0.675 | 0.688 |
| Random Forest (scratch) | 0.374 | 0.689 | 0.708 |
| Logistic Regression | 0.516 | 0.672 | 0.649 |
| **Stacked (boss of the 3)** | **0.521** | **0.699** | 0.671 |

The stacked model had the best F1 (0.521) and the best AUC (0.699), which is a large improvement compared to Gradient Boosting and Random Forest (an increase of about 0.10 to 0.15 in F1). Compared with Logistic Regression, the F1 gain is minuscule, but the AUC gain is clearer (0.699 vs 0.672), meaning that the boss is overall better at ranking students by risk. When it comes to accuracy, the boss is lower than Random Forest and Gradient Boosting, which can be explained by Logistic Regression using the balanced setting, which accepts more false alarms in an attempt to catch more at-risk students. Overall, for an early-warning tool, missing a student who needs help is more detrimental than a false alarm, so I think this is a fair trade-off.

## Online Learning (Chapter 19.8.6)

Usually, a model is trained once on a fixed set of data. However, in a real-world setting, students arrive over time and true results tend to come later. Online learning means the model makes a prediction first, then sees the real answer, then learns from it. This is important since schools and circumstances are ever-changing.

### Implementation

First, I shuffled the students and used the first 40% of students as the starting data (what is known on day 1). The other 60% arrive in six batches of roughly forty students. For each batch, every strategy makes its predictions first, and afterwards the true answers are revealed. This is repeated with 10 different shuffles, and the scores are averaged.

The strategies that were compared:

- **Static:** the models are trained once on the starting data and never updated again.
- **Retrained:** after each batch, the models are retrained on everything seen so far.
- **Weighted Majority:** a method from *Artificial Intelligence: A Modern Approach* (19.8.6). The models are treated as experts, each starting with a weight of 1 to signify equal trust. For every new student, the experts vote, and each vote counts by its weight. After the true answer is revealed, every expert that was wrong has its weight halved, so reliable experts keep their say while unreliable ones eventually fade out.

### Results

| Strategy | F1 | Accuracy |
|---|---|---|
| Gradient Boosting, static | 0.408 | 0.676 |
| Gradient Boosting, retrained | 0.416 | 0.682 |
| Forest, static | 0.333 | 0.691 |
| Forest, retrained | 0.403 | 0.711 |
| Logistic Regression, static | 0.444 | 0.604 |
| Logistic Regression, retrained | 0.484 | 0.626 |
| Weighted Majority (3 static experts) | 0.370 | 0.689 |

The average final weights of the experts were: Gradient Boosting 0.235, Random Forest 0.764, and Logistic Regression 0.001.

The results demonstrated that retraining helped every model, with a rise in F1 and accuracy for all three. Learning from more students helped, and even the Forest, which was initially the weakest, gained the most by the end. It also showed that Weighted Majority trusted the Forest the most given its accuracy. The least trusted of the three was Logistic Regression, because it made the most mistakes.

## Reflection

My favorite part of this project was being able to build models that were able to learn and retain information. Truthfully, it felt on brand with I’ve come to learn from this course and actually being able to implement something like this felt really rewarding once I finally got it to work properly.  In contrast, I think my least favorite part had to do with the implementation of the extensions themselves. How I see it, it’s one thing to already be given a semi-structured code and be asked to add to it (Phase 1) but it’s another thing entirely to have to now implement extensions from virtually scratch. One of the things I struggled with the most was figuring out the best way to manipulate the data given to me so that I could get the models to do what they needed to do. One example I think of off the top of my head was when I was trying to create the online learning extension and figuring out the best way to stimulate a changing dataset. In the end, I ran with the idea to just have the students “arrive” in batches but there was a lot of moments during phase 2 where I had to stop, pseudocode, and leave comments for myself to remind myself what needed to be done and what I wanted the end result to look like. 

A topic that did change my perspective was decision trees since I had to utilize it in both phase 1 and phase 2 when building out the models. It also helped me better understand and handle using mutual information when I was creating the feature selection extension. My opinion of the usefulness definitely went up for this topic after having to use them for this project. If I had more time, I would want to improve the online learning extension since I felt like I spent the most time with it. I would want to see if changing the batch sizes affects the outcome, whether it improves or worsens the overall performance. Additionally, if I had more time I would look like to try implementing Neutral Networks since I think it would be interesting to see if this method could identify complex relationships between the grades and the information given about the student themselves.


## Bibliography

- Russell, S. and Norvig, P. (2021). *Artificial Intelligence: A Modern Approach*, 4th edition. Pearson. Sections 19.3 (decision trees), 19.4 (model selection), and 19.8 (ensemble learning, including 19.8.3 stacking and 19.8.6 online learning).
- Python Software Foundation. *The Python Tutorial*. docs.python.org
- GeeksforGeeks. (2026, June 11). Feature selection techniques in machine learning. https://www.geeksforgeeks.org/machine-learning/feature-selection-techniques-in-machine-learning/ (for concept understanding)

## How to Run the Code

Run from the project folder.

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Phase 1: run the tests

```bash
pytest tests/test_phase_1.py
```

### 3. Phase 2: run the three extensions

```bash
python phase2.py
```
