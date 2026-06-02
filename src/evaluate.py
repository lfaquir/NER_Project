import pickle
from datasets import load_dataset
from features import word2features
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score

print("Chargement dataset...")

dataset = load_dataset("conll2003")
label_names = dataset["train"].features["ner_tags"].feature.names

# charger modèle
with open("models/ner_model.pkl", "rb") as f:
    model = pickle.load(f)

X_test = []
y_test = []

print("Préparation données test...")

for sample in dataset["test"]:

    tokens = sample["tokens"]
    ner_tags = sample["ner_tags"]

    X_test.append([
        word2features(tokens, i)
        for i in range(len(tokens))
    ])

    y_test.append([
        label_names[tag]
        for tag in ner_tags
    ])

print("Prédiction...")

y_pred = model.predict(X_test)

# résultats
print("\n=== RAPPORT DE CLASSIFICATION ===\n")

print(classification_report(y_test, y_pred))

print("\n=== SCORES GLOBAUX ===")
print("Precision :", precision_score(y_test, y_pred))
print("Recall    :", recall_score(y_test, y_pred))
print("F1-score  :", f1_score(y_test, y_pred))

with open("results/metrics.txt", "w", encoding="utf-8") as f:
    f.write(classification_report(y_test, y_pred))
    f.write("\n\nPrecision: " + str(precision_score(y_test, y_pred)))
    f.write("\nRecall: " + str(recall_score(y_test, y_pred)))
    f.write("\nF1: " + str(f1_score(y_test, y_pred)))