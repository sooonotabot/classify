from transformers import pipeline

# Load pre-trained zero-shot classifier
classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")

# Define the text to classify
text = "The patient is experiencing severe headaches and nausea."

# Define candidate labels (new unseen categories)
candidate_labels = ["Neurology", "Cardiology", "Psychiatry"]

# Perform Zero-Shot Classification
result = classifier(text, candidate_labels)

print("Classification Results:")
for label, score in zip(result["labels"], result["scores"]):
    print(f"{label}: {score:.4f}")
