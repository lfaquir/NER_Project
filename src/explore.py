from datasets import load_dataset

dataset = load_dataset("conll2003")

print("=== PREMIER EXEMPLE ===")
print(dataset["train"][0])

print("\n=== TOKENS ===")
print(dataset["train"][0]["tokens"])

print("\n=== NER TAGS ===")
print(dataset["train"][0]["ner_tags"])