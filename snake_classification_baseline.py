import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score
)
from skimage.feature import local_binary_pattern
from tqdm import tqdm

# PATHS
DATA_DIR = "Snake_Classification_data/train"
CATEGORIES = ["Non Venomous", "Venomous"]

# FEATURE EXTRACTION
def extract_features(img_path):
    img = cv2.imread(img_path)
    if img is None:
        return None

    img = cv2.resize(img, (128, 128))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_float = img / 255.0

    hist_r = cv2.calcHist([img_float.astype("float32")], [0], None, [16], [0, 1])
    hist_g = cv2.calcHist([img_float.astype("float32")], [1], None, [16], [0, 1])
    hist_b = cv2.calcHist([img_float.astype("float32")], [2], None, [16], [0, 1])
    color_hist = np.concatenate([hist_r, hist_g, hist_b]).flatten()
    color_hist /= (color_hist.sum() + 1e-6)

    gray = cv2.cvtColor((img_float * 255).astype("uint8"), cv2.COLOR_RGB2GRAY)
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    hist_lbp, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 59))
    hist_lbp = hist_lbp.astype("float")
    hist_lbp /= (hist_lbp.sum() + 1e-6)

    return np.hstack([color_hist, hist_lbp])


# LOAD DATA
data, labels = [], []
counts = {}

for label, category in enumerate(CATEGORIES):
    folder = os.path.join(DATA_DIR, category)
    counts[category] = len(os.listdir(folder))
    print(f"{category}: {counts[category]} images")

    for file in tqdm(os.listdir(folder), desc=f"Processing {category}"):
        path = os.path.join(folder, file)
        features = extract_features(path)
        if features is not None:
            data.append(features)
            labels.append(label)

X = np.array(data)
y = np.array(labels)

print(f"\nDataset shape: {X.shape}, Labels: {y.shape}")

# TRAIN/TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)


# RANDOM FOREST CLASSIFIER (BALANCED)
print("\nTraining Random Forest (balanced)...")

clf = RandomForestClassifier(
    n_estimators=150,
    class_weight="balanced_subsample",
    random_state=42
)

clf.fit(X_train, y_train)


# EVALUATION
y_pred = clf.predict(X_test)

print("\n=== Classification Report ===")
print(classification_report(y_test, y_pred, target_names=CATEGORIES))
print("Accuracy:", accuracy_score(y_test, y_pred))


# CONFUSION MATRIX
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CATEGORIES)
disp.plot(cmap="Blues")
plt.title("Confusion Matrix")
plt.show()
