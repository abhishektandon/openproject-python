import torch
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from pathlib import Path

# 1. Load embeddings
print(f"Loading CLIP ADD")
BASE_DIR = Path(__file__).resolve().parent   # folder of this script

embedding_file_add = BASE_DIR.parent / "fused_add_embeddings.pt"
# embedding_file_add = "../fused_add_embeddings.pt"
embeddings_dict = torch.load(embedding_file_add)

# 2. Build features and labels
# image_names = sorted(list(embeddings_dict.keys()))[:2000]
# print(type(embeddings_dict))
# print(type(embeddings_dict[image_names[2]]))
# print(embeddings_dict[image_names[2]])
# X = torch.stack([embeddings_dict[name] for name in image_names]).numpy()
X = embeddings_dict["fused_embeddings"].float().numpy()
print("X shape:",X.shape)

# image_names = sorted(list(X))[:2000]

# y1 = embeddings_dict["label1"].numpy()
# y2 = embeddings_dict["label2"].numpy()

# Example label extraction:
# filename like "00001.bmp" --> label = "001"
def extract_label(num_samples=6000):
    label1 = []  # separate class for left and right palm
    label2 = []  # same class for same person

    for i in range(num_samples):
        sample_num = i + 1
        person_id = (sample_num - 1) // 20
        within_person = (sample_num - 1) % 20
        label2.append(person_id)
        if within_person < 10:
            label1.append(2 * person_id)       # left palm class
        else:
            label1.append(2 * person_id + 1)   # right palm class
    
    print("First 40 Label1:", label1[:40])
    print("First 40 Label2:", label2[:40])
    
    return label1, label2

print(f"\nExtracting Labels")
label1, label2 = extract_label(len(X))
y = label1
print(f"Labels => {len(y)}")

# 3. Normalize embeddings
X = X / np.linalg.norm(X, axis=1, keepdims=True)

# 4. Encode labels as integers
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# 5. Train-test split
print(f"\nSplitting Data into train and test")
image_names = list(range(len(X)))
X_train, X_test, y_train, y_test, train_names, test_names = train_test_split(
    X, y_encoded, image_names,
    test_size=0.4,
    random_state=42,
    stratify=y_encoded
)

"""KNN CLASSIFICATION"""
# 6.1 Train kNN classifier
print(f"\nTraining KNN Classifier")
knn = KNeighborsClassifier(n_neighbors=5, metric="cosine")
knn.fit(X_train, y_train)

# 7.1 Predict
print(f"\nPredicting classes")
y_pred = knn.predict(X_test)

# 8.1 Evaluate
print(f"\nCalculating accuracy")
acc = accuracy_score(y_test, y_pred)
print(f"Accuracy: {acc:.4f}")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=[str(c) for c in label_encoder.classes_]
))

"""SVM CLASSIFICATION"""
# 6.2 Train SVM classifier
print(f"\nTraining SVM Classifier")
svm = SVC(kernel="linear")
svm.fit(X_train, y_train)

# 7.2 Predict
print(f"\nPredicting classes")
y_pred = svm.predict(X_test)

# 8.2 Evaluate
print(f"\nCalculating accuracy")
acc = accuracy_score(y_test, y_pred)
print(f"Accuracy: {acc:.4f}")


print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=[str(c) for c in label_encoder.classes_]
))