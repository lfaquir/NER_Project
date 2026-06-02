from datasets import load_dataset
from features import word2features

dataset = load_dataset("conll2003")

# récupérer les labels (conversion index → texte)
label_names = dataset["train"].features["ner_tags"].feature.names

X_train = []
y_train = []

print("Préparation des données...")

for sample in dataset["train"]:

    tokens = sample["tokens"]
    ner_tags = sample["ner_tags"]

    # FEATURES (X)
    X_train.append(
        [word2features(tokens, i) for i in range(len(tokens))]
    )

    # LABELS (y)
    y_train.append(
        [label_names[tag] for tag in ner_tags]
    )

print("✔ X_train:", len(X_train))
print("✔ y_train:", len(y_train))
print("Exemple X_train[0]:")
print(X_train[0][:2])  # juste aperçu
print("Exemple y_train[0]:")
print(y_train[0])