# GenreVision: Predicting Netflix Genres from Descriptions 🎬

Can a short plot description tell us a title's genre? GenreVision cleans **8,807 Netflix descriptions**, turns them into **TF-IDF** features and compares four classic machine learning models on an **8-genre** classification task. Each model gets a baseline, grid-search tuning with 5-fold cross-validation, and a final test evaluation.

![Model comparison](figures/model_comparison.png)

## Results (test set, 1,433 titles)

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Best hyperparameters |
|---|---|---|---|---|---|
| K-Nearest Neighbors | 0.532 | 0.532 | 0.424 | 0.444 | k = 11, cosine distance, distance weights |
| Multinomial Naïve Bayes | **0.619** | **0.604** | 0.507 | 0.519 | α = 0.5, uniform priors |
| Logistic Regression | 0.605 | 0.545 | 0.549 | 0.544 | C = 1, liblinear, balanced classes |
| Linear SVM | 0.602 | 0.534 | **0.567** | **0.546** | C = 0.1, balanced classes |

## Key findings
- **Linear SVM is the best balanced model** (highest macro F1, 0.546), with Logistic Regression a close second.
- **Naïve Bayes has the highest accuracy** (0.619) but is weaker on small genres, so accuracy alone would pick the wrong model.
- **Class weighting matters:** both linear models chose `class_weight="balanced"`, which lifted recall on rare genres.
- **Easy vs. hard genres:** Documentary (F1 0.77) and Children & Family (0.70) are recognized best; Animation is hardest (F1 0.22, only 197 titles), and Drama is often confused with Comedy and Action.
- **Speed:** every tuned model trains in under a quarter of a second; KNN is the slowest at prediction time because it compares each title with all training titles.

![Confusion matrices](figures/confusion_matrices.png)

## Dataset
[Netflix Movies and TV Shows](https://www.kaggle.com/datasets/shivamb/netflix-shows) by Shivam Bansal (Kaggle, version 5), stored in `data/netflix_titles.csv`: 8,807 titles × 12 columns.

- **Input:** `description` (a one-sentence plot summary)
- **Target:** the first category in `listed_in`, merged into 8 genres: Action & Adventure, Animation, Children & Family, Comedy, Crime, Documentary, Drama, Horror

![Genre distribution](figures/genre_distribution.png)

## Pipeline
1. **Genre mapping:** first listed category → one of 8 merged genres (e.g. *Dramas* and *TV Dramas* → Drama)
2. **Text cleaning:** HTML unescape, lowercase, remove links, punctuation and extra spaces
3. **Data quality:** drop missing or unmapped rows, duplicate IDs, duplicate descriptions and descriptions with conflicting labels → **7,162 titles**
4. **Split:** stratified 80/20 train/test split (`random_state=42`)
5. **Features:** TF-IDF with English stop words, unigrams + bigrams, `min_df=2`, 10,000 features, sublinear TF; fitted on training data only
6. **Models:** baseline → `GridSearchCV` (stratified 5-fold, macro F1) → final model on the test set
7. **Evaluation:** accuracy, macro precision / recall / F1, per-genre reports, confusion matrices, training and prediction times

## Project structure
```
├── data/
│   └── netflix_titles.csv
├── notebooks/
│   └── genrevision.ipynb
├── figures/
└── requirements.txt
```

## How to run
```bash
pip install -r requirements.txt
cd notebooks
jupyter notebook genrevision.ipynb
```

The notebook keeps the outputs of the original run (Google Colab, scikit-learn 1.6.1). Re-running it in another environment can shift individual scores by about one percentage point, but the ranking and conclusions stay the same.

## Tools
Python · pandas · scikit-learn · Matplotlib · Jupyter / Google Colab

## Limitations and next steps
- Only the first listed category is used as the label, while many titles belong to several genres. A multi-label model would be more realistic.
- Descriptions are short (one sentence), which limits how much the text can reveal.
- Rare genres (Animation, Horror) have few examples. Data augmentation or sentence embeddings / transformer models could improve them.
