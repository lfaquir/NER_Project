import pickle
from features import word2features

# charger le modèle entraîné
with open("models/ner_model.pkl", "rb") as f:
    model = pickle.load(f)

# phrase de test
sentence = ["CGI", "opened", "a", "new", "project", "in", "Fez"]

# transformation en features
X = [word2features(sentence, i) for i in range(len(sentence))]

# prédiction
predictions = model.predict_single(X)

print("\n=== RÉSULTAT ===\n")

for word, tag in zip(sentence, predictions):
    print(f"{word} → {tag}")