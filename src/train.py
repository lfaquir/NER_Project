from datasets import load_dataset
from features import word2features
import sklearn_crfsuite
import pickle

print("Chargement dataset...")

dataset = load_dataset("conll2003")
label_names = dataset["train"].features["ner_tags"].feature.names

X_train = []
y_train = []

print("Préparation des données...")

for sample in dataset["train"]:

    tokens = sample["tokens"]
    ner_tags = sample["ner_tags"]

    X_train.append([
        word2features(tokens, i)
        for i in range(len(tokens))
    ])

    y_train.append([
        label_names[tag]
        for tag in ner_tags
    ])

print("Entraînement du modèle CRF...")

crf = sklearn_crfsuite.CRF(
    algorithm='lbfgs',
    c1=0.1,
    c2=0.1,
    max_iterations=100,
    all_possible_transitions=True
)

crf.fit(X_train, y_train)

print("Modèle entraîné ✔")

# sauvegarde du modèle
with open("models/ner_model.pkl", "wb") as f:
    pickle.dump(crf, f)

print("Modèle sauvegardé dans models/ner_model.pkl ✔")