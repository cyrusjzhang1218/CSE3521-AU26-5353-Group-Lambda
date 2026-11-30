import os
import time
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import log_loss
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

class TrackedMLPClassifier(MLPClassifier):

    def _update_no_improvement_count(self, early_stopping, X, y, sample_weight):
        # Let scikit-learn perform its original early-stopping logic
        super()._update_no_improvement_count(
            early_stopping, X, y, sample_weight
        )

        # Record validation loss after each epoch
        if early_stopping:
            if not hasattr(self, "validation_losses_"):
                self.validation_losses_ = []

            probabilities = self.predict_proba(X)
            loss = log_loss(y, probabilities, labels=self.classes_)
            self.validation_losses_.append(loss)


featureRep = "TF-IDF"


#Load data
trainDataFile = pd.read_excel("data/UsuableData_80%.xlsx")
testDataFile = pd.read_excel("data/UsuableData_20%.xlsx")

def prepareBinaryData(dataFile):
    dataFile = dataFile[["Summary", "Text", "Score"]].copy()
    dataFile = dataFile.dropna(subset = ["Text", "Score"])
    dataFile = dataFile[dataFile["Score"] != 3].copy()
    dataFile["combinedText"] = dataFile["Summary"].fillna("").astype(str) + " " + dataFile["Summary"].fillna("").astype(str) + " " + dataFile["Text"].astype(str)
    dataFile["Sentiment"] = (dataFile["Score"] >= 4).astype(int)
    return dataFile

trainingData = prepareBinaryData(trainDataFile)
testingData = prepareBinaryData(testDataFile)

#Vectorize features
vectorizer = TfidfVectorizer(
    ngram_range = (1, 2), #captures 2-word phrases like "not good"
    max_features = 20000, #keeps top 20k most informative unigrams + bigrams
    sublinear_tf = True #scales word frequencies logarithmically
)
xTrain = vectorizer.fit_transform(trainingData["combinedText"])
yTrain = trainingData["Sentiment"]

xTest = vectorizer.transform(testingData["combinedText"])
yTest = testingData["Sentiment"]

#Configure and Train FNN
fnnModel = TrackedMLPClassifier(
    hidden_layer_sizes = (32,), #single hidden layer with 64 neurons
    activation = "relu", #ReLU activation function
    solver = "adam", #Adam optimizer
    alpha = 0.004, #L2 regularization to prevent overfitting
    batch_size = 128, #mini-batch size for gradient descent, 32 is best accuracy but takes longer to train
    learning_rate_init = 1e-3, #initial learning rate for Adam optimizer
    max_iter = 20, #max epochs, early stopping will usually halt sooner,
    early_stopping = True, #reverts to best model if validation score doesn't improve for n_iter_no_change epochs
    validation_fraction = 0.1, #automatically reserves 10% of xTrain as validation set
    n_iter_no_change = 3, #stop if validation score doesn't improve for 3 epochs
    random_state = 42, #seed to reproduce results
    verbose = True #prints epoch-by-epoch training loss and validation score
)

print(f"\n--- Training Feedforward Neural Network ({featureRep}) ---")
startTime = time.time()
fnnModel.fit(xTrain, yTrain)
trainTime = time.time() - startTime
print(f"Training completed in {trainTime:.2f} seconds ({fnnModel.n_iter_} epochs).")

###Testing model and report

#Testing FNN model
yPred = fnnModel.predict(xTest)

#Showing Results
print(f"\n--- FNN ({featureRep}) Results (20% Test Set) ---")
print(f"Training Time: {trainTime:.2f}s")
print(f"Accuracy: {accuracy_score(yTest, yPred):.4f}")
print(f"Precision: {precision_score(yTest, yPred):.4f}")
print(f"Recall: {recall_score(yTest, yPred):.4f}")
print(f"F1-Score: {f1_score(yTest, yPred):.4f}")

labels = [0, 1]
labelNames = ["Negative (0)", "Positive (1)"]
cm = confusion_matrix(yTest, yPred, labels = labels)
print("\nConfusion Matrix (rows=Actual, cols=Predicted):")
print(pd.DataFrame(cm, index = labelNames, columns = labelNames))

print("\nDetailed Classification Report:")
print(classification_report(yTest, yPred, target_names = labelNames))

#Plot Training and Validation Loss Curves
epochs = range(1, len(fnnModel.loss_curve_) + 1)

plt.figure(figsize=(8, 5))

plt.plot(epochs, fnnModel.loss_curve_, "b-o", label="Training Loss")
plt.plot(epochs, fnnModel.validation_losses_, "r--s", label="Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("Log Loss")
plt.title("FNN Training and Validation Loss (TF-IDF)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig("fnn_loss_experiment.png", dpi=300)
plt.close()

print("\nSaved graph to 'fnn_loss_experiment.png'")



#Export Model & Vectorizer for the Streamlit App
export = "y"

if export.lower() == "y":
    joblib.dump(fnnModel, "models/fnn_tfidf_model.joblib")
    joblib.dump(vectorizer, "models/fnn_tfidf_vectorizer.joblib")



#Model comparison CSV Export
def exportModelScores(modelName, featureRep, yTest, yPred, trainTime):
    report = classification_report(yTest, yPred, output_dict = True)
    tn, fp, fn, tp = confusion_matrix(yTest, yPred, labels = [0, 1]).ravel()

    row = pd.DataFrame([{
        "Model": modelName,
        "Representation": featureRep,
        "Train_Time_seconds": round(trainTime, 2),
        "Accuracy": round(accuracy_score(yTest, yPred), 4),
        "Precision": round(precision_score(yTest, yPred), 4),
        "Recall": round(recall_score(yTest, yPred), 4),
        "F1_Score": round(f1_score(yTest, yPred), 4),
        "Neg_Precision": round(report["0"]["precision"], 4),
        "Neg_Recall": round(report["0"]["recall"], 4),
        "Neg_F1": round(report["0"]["f1-score"], 4),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
    }])

    csvPath = "model_comparison.csv"
    fileExists = os.path.isfile(csvPath)
    row.to_csv(csvPath, mode = "a", header = not fileExists, index = False) 

exportModelScores("FNN", featureRep, yTest, yPred, trainTime)