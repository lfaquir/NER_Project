from datasets import load_dataset

dataset = load_dataset("conll2003")

labels = dataset["train"].features["ner_tags"].feature.names

print("=== LABELS NER ===")
for i, label in enumerate(labels):
    print(i, ":", label)