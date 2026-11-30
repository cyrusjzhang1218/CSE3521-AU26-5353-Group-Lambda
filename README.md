# AI-Powered Sentiment Analysis of Amazon Food Reviews

**CSE 3521 — Survey of Artificial Intelligence I**  
**Autumn 2026 | Group Lambda**

## Project Overview

This project uses machine learning to classify customer sentiment in Amazon food reviews. The system analyzes written customer feedback and classifies reviews as positive or negative using three model families: Naive Bayes, Logistic Regression, and a Feedforward Neural Network (FNN). The models use Bag of Words or TF-IDF features. The Streamlit application compares predictions from all five trained models.

The goal is to help e-commerce vendors and product managers understand customer satisfaction, identify negative feedback, and prioritize reviews for further investigation.

The Streamlit application allows users to submit review text, optionally include a review summary, and compare sentiment predictions. It is deployed on Streamlit Community Cloud:

**Live app:** https://group-lambda-sentiment.streamlit.app

## Team Members

| Name | Role |
|---|---|
| Jian Zhang | Project Lead |
| Bimal Timsina | Analyst / Writer |
| Dmitry Volf | App Engineer |
| Raynor He | Data Engineer |
| Jayden Vidican | ML Engineer |

## Quick Start

These steps run the Streamlit app locally. Python 3.13 is recommended (tested locally with Python 3.13.17). Trained models are located in `models/`, so retraining is not required to run the app.

1. Clone the repository and enter the project directory:

   ```bash
   git clone https://github.com/cyrusjzhang1218/CSE3521-AU26-5353-Group-Lambda.git
   cd CSE3521-AU26-5353-Group-Lambda
   ```

2. Install dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

   The saved models were created with scikit-learn 1.9.1. Use the pinned versions in `requirements.txt` to ensure compatibility.

3. Start the app from the repository root:

   ```bash
   python -m streamlit run app.py
   ```

   Then open http://localhost:8501. Stop the app with Ctrl+C.

Before every deployment, run the test-set verification from the repository root:

```bash
python -m scripts.check_model_metrics
```

The check evaluates every saved model against `data/model_metrics.csv` and fails if a metric differs at four decimal places or a confusion-matrix count differs. Confirm that all five models pass before deploying.

## Web Application

The app is in `app.py`. Enter a review and, optionally, a review summary, then select **Analyze sentiment**. The four sample-review buttons load example reviews. Use **Clear** to reset the review and summary; submitting empty review text shows a prompt instead of running predictions. The interface follows Streamlit's selected light or dark theme.

| Tab | What it shows |
|---|---|
| Predictions | Results grouped by model family, with the predicted label (positive or negative), probability of positive sentiment, prediction confidence, and a one-line agreement summary |
| Model comparison | Held-out metrics, a score comparison chart, per-model confusion matrices, FNN loss curve, and available training times |
| About | A short explanation of how the models process a review |

All five saved models are used for each prediction. The review summary is optional; when provided, each model applies the summary repetition count used during training.

### How the app builds each model's input

Each model must receive text in the same format it was trained on, and must be paired with its own vectorizer. The files in `models/` are named `<key>_model.joblib` and `<key>_vectorizer.joblib`.

| Key | Model | Review summary is included |
|---|---|---|
| `nb_bow` | Naive Bayes, Bag of Words | twice, then the review text |
| `nb_tfidf` | Naive Bayes, TF-IDF | twice, then the review text |
| `lr_bow` | Logistic Regression, Bag of Words | once, then the review text |
| `lr_tfidf` | Logistic Regression, TF-IDF | once, then the review text |
| `fnn_tfidf` | Feedforward Neural Network, TF-IDF | twice, then the review text |

The `MODELS` list at the top of `app.py` stores these settings. If a model is retrained with a different input format, update it there.

## Dataset

The project uses the [Amazon Fine Food Reviews dataset](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews), containing 568,454 customer reviews.

The primary attributes are

- **Text** — Written customer reviews
- **Summary** — Optional short review summaries
- **Score** — Five-star customer ratings used for sentiment labeling

The project uses binary sentiment classification.

Group Lambda uses a 50,000-review sample generated from the original dataset using the instructor-assigned random seed of 45. This sample is used consistently throughout model development and evaluation. Preliminary analysis showed that five-star reviews account for 63.83% of the sample, indicating a substantial imbalance toward higher ratings.

**Labels:** reviews with 4 or 5 stars are positive (1), and reviews with 1 or 2 stars are negative (0). Three-star reviews are excluded. After removing 3,728 neutral reviews and 3,379 duplicate review texts, 42,893 labeled reviews remain (36,107 positive and 6,786 negative). The fixed split reserves 80% for model development (34,314 reviews) and 20% for testing (8,579 reviews). The FNN reserves 10% of the development partition internally for validation. All models are evaluated on the same test set.

**Files in `data/`** that the training scripts read:

- `UsuableData_80%.xlsx`: the fixed model development partition
- `UsuableData_20%.xlsx`: the held-out test split
- `BoW_0.1%Removed_filtered.xlsx`: the filtered vocabulary used by the Naive Bayes and Logistic Regression models

The existing processed Excel files are sufficient to reproduce the M4 training runs. The original Kaggle dataset is needed only to reconstruct the sample and preprocessing from scratch.


## Models

**Feature representations**

- Bag of Words (BoW): word counts over a shared vocabulary of 3,716 words, built by removing infrequent words and common stopwords. Used by Naive Bayes and Logistic Regression.
- TF-IDF: the same shared vocabulary, with words weighted by how distinctive they are across reviews. Used by Naive Bayes and Logistic Regression.
- TF-IDF for the neural network: its own vectorizer with unigrams and bigrams, a maximum of 20,000 features, and sublinear term frequency.

**Models**

- Naive Bayes: multinomial Naive Bayes with alpha = 1.0
- Logistic Regression: the regularization strength C was chosen with 5-fold grid search over 0.01, 0.1, 1.0 and 10.0, scored by F1. The best value was C = 0.1 for BoW and C = 10.0 for TF-IDF.
- Feedforward Neural Network: scikit-learn `MLPClassifier` with one hidden layer of 32 ReLU units, Adam optimizer, L2 regularization alpha = 0.004, learning rate = 0.001, batch size 128, and a maximum of 20 epochs. Early stopping uses validation accuracy with a patience setting of 3 and restores the best validation accuracy weights. The validation fraction is 0.10 and the random state is 42. The finalized run stopped after eight epochs.

## Results

All scores are on the 8,579-review held-out test set. Precision, recall and F1 are for the positive class. A baseline that always predicts positive reaches 0.8459 accuracy.

| Model | Accuracy | Precision | Recall | F1 | Training time |
|---|---|---|---|---|---|
| Naive Bayes (BoW) | 0.9193 | 0.9581 | 0.9460 | 0.9520 | 0.032305 s |
| Naive Bayes (TF-IDF) | 0.8875 | 0.8854 | 0.9960 | 0.9374 | 0.037224 s |
| Logistic Regression (BoW) | 0.9278 | 0.9396 | 0.9775 | 0.9582 | 0.1373 s |
| Logistic Regression (TF-IDF) | 0.9291 | 0.9442 | 0.9738 | 0.9588 | 0.15365 s |
| Feedforward NN (TF-IDF) | 0.9552 | 0.9657 | 0.9819 | 0.9738 | 37.77 s |

Training times are four-run averages of model fitting only, measured on one machine. They vary with background load and thermal throttling.

The expected test metrics and confusion-matrix counts are also recorded in `data/model_metrics.csv`. Run `python -m scripts.check_model_metrics` before each deployment to compare the saved models against these reported values.

The FNN achieves the highest test accuracy (95.52%) and positive sentiment F1 score (0.9738). It correctly identifies 1,069 of 1,322 negative test reviews (80.86% negative recall).

**Confusion matrices** (rows are actual, columns are predicted; order is negative, positive):

| Model | Matrix |
|---|---|
| Naive Bayes (BoW) | [[1022, 300], [392, 6865]] |
| Naive Bayes (TF-IDF) | [[386, 936], [29, 7228]] |
| Logistic Regression (BoW) | [[866, 456], [163, 7094]] |
| Logistic Regression (TF-IDF) | [[904, 418], [190, 7067]] |
| Feedforward NN (TF-IDF) | [[1069, 253], [131, 7126]] |

**Known limitations**

- FNN hyperparameter exploration included repeated evaluation
  on the test set, limiting its independence as a final estimate.
- TF-IDF features are fitted before the internal FNN validation
  split, introducing potential preprocessing leakage.
- Logistic Regression's TF-IDF features are fitted before
  cross-validation, introducing potential preprocessing leakage
  between validation folds.  
- Negative reviews are harder to catch than positive ones. Recall on negative reviews is about 0.81 for the FNN and 0.66 to 0.68 for Logistic Regression. Only about 16% of labeled reviews are negative, so overall accuracy alone does not fully describe performance.
- Reviews with mixed sentiment and reviews that use negation were the main error patterns found in the Milestone 2 error analysis.
- Naive Bayes with TF-IDF predicts almost every review as positive, so it misses most negative reviews.
- The FNN's increasing validation loss suggests signs of overfitting, despite its strong test metrics.

## Retraining the Models

Run all commands from the repository root. Install the
dependencies from requirements.txt before retraining.

### Naive Bayes

- BoW: `python code/NBModel.py 1`
- TF-IDF: `python code/NBModel.py 2`

### Logistic Regression

- BoW: `python code/LRModel.py 1`
- TF-IDF: `python code/LRModel.py 2`

### Feedforward Neural Network

Run `python code/FNNModel.py`.

The FNN uses the finalized configuration of 32 hidden neurons,
alpha = 0.004, batch size = 128, learning rate = 0.001,
and a maximum of 20,000 TF-IDF features.

The script generates two figures:

- `fnn_learning_curves.png`: Training loss and validation accuracy.
- `fnn_loss_experiment.png`: Training and validation loss.

All three training scripts automatically export their trained
models and vectorizers to the `models/` directory.
The FNN uses a tracked MLPClassifier subclass during training
but exports a standard MLPClassifier for Streamlit compatibility.

Retraining overwrites existing model and vectorizer files.
The FNN script also regenerates both training graphs.
Use the pinned dependency versions in `requirements.txt`.
Results and training times may vary across software versions
and hardware environments.

After exporting models, run:

```bash
python -m scripts.check_model_metrics
```

The expected evaluation results are maintained separately in
`data/model_metrics.csv`.

## Jupyter Notebooks

The `notebooks/` directory provides an interactive overview of
data exploration, feature engineering, and model training.

### Running the Notebooks

1. Install the dependencies from `requirements.txt`.
2. Install the Microsoft Python and Jupyter extensions in VS Code.
3. Open a notebook (`.ipynb`) from the `notebooks/` directory.
4. Select the appropriate Python kernel.
5. If prompted to install Jupyter or ipykernel, follow the
   installation prompt.
6. Click **Run All** to execute the notebook.

### Available Notebooks

- `01_Data_Exploration.ipynb` — Dataset exploration and statistics.
- `02_Feature_Engineering.ipynb` — Text preprocessing, BoW, and TF-IDF.
- `03_Model_Training.ipynb` — Model training, evaluation, and verification.

Retraining is disabled by default in the model training notebook
to prevent overwriting the finalized models.

The notebooks are not required to run the Streamlit application.

## Repository Structure

| Path | Contents |
|---|---|
| `app.py` | Streamlit application |
| `scripts/check_model_metrics.py` | Checks saved-model metrics against the held-out test split and metrics CSV |
| `data/model_metrics.csv` | Expected held-out test metrics for all five models |
| `code/NBModel.py` | Naive Bayes training and evaluation |
| `code/LRModel.py` | Logistic Regression training and evaluation |
| `code/FNNModel.py` | FNN training, evaluation, loss curves, and model export |
| `data/` | Cleaned train and test splits and the filtered vocabulary |
| `models/` | Saved model and vectorizer files (`.joblib`) |
| `requirements.txt` | Python dependencies with pinned versions |
| `fnn_learning_curves.png` | FNN training loss and validation accuracy |
| `fnn_loss_experiment.png` | FNN training and validation loss curves |
| `.devcontainer/` | Development environment configuration |
| `notebooks/` | Exploratory data analysis, feature engineering, and model training |
| `report/` | Final project report and presentation slides |

## Project Milestones

The following dates are the team's existing planning targets. Refer to Carmen for official submission and presentation deadlines.

| Milestone | Target Date | Deliverable |
|---|---|---|
| M1 | November 10, 2026 | Project charter, dataset exploration, and technical plan |
| M2 | November 18, 2026 | Initial feature pipeline, classical model, and evaluation |
| M3 | November 25, 2026 | Complete model comparison and Streamlit prototype |
| M4 | November 30, 2026 | Final report, presentation, and deployed application |
| Final Preparation | December 2, 2026 | Testing, demonstration rehearsal, and Q&A preparation |

## Project Status

As of M4: all five model variants are available in the deployed Streamlit app. The interface includes sample reviews and grouped model comparisons. Run the held-out metrics check before deploying changes; sample inputs can be checked manually in the app.
