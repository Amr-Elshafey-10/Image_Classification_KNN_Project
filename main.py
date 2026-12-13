"""
Image Classification Using K-Nearest Neighbors (KNN)
Techniques: Histogram Equalization, Feature Extraction (Color Histogram), KNN
Deliverable: Classification accuracy for different K values
"""
import os
from collections import Counter

import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from sklearn.model_selection import train_test_split

DATASET_PATH = "Dataset"
CATEGORIES = ["Cats", "Dogs", "Birds"]
IMG_SIZE = (64, 64)
K_VALUES = [1, 3, 5, 7, 9, 11]
# Distance functions from the lecture (Minkowski with p=3 so it differs
# from Manhattan (p=1) and Euclidean (p=2))
DISTANCES = {"Euclidean": 2, "Manhattan": 1, "Minkowski (p=3)": 3}

os.makedirs("Results", exist_ok=True)


# ------------------------------------------------------------------
# Main functions
# ------------------------------------------------------------------
def load_dataset(path, categories, size):
    """Read every image, resize it, and keep its class label."""
    images, labels = [], []
    for category in categories:
        folder = os.path.join(path, category)
        for name in os.listdir(folder):
            img = cv2.imread(os.path.join(folder, name))
            if img is not None:
                images.append(cv2.resize(img, size))
                labels.append(category)
    return images, np.array(labels)


def equalize_image(image):
    """Histogram Equalization applied on the brightness (Y) channel."""
    y, cr, cb = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb))
    y = cv2.equalizeHist(y)
    return cv2.cvtColor(cv2.merge((y, cr, cb)), cv2.COLOR_YCrCb2BGR)


def extract_features(image):
    """Feature extraction: normalized 8x8x8 HSV color histogram (512 values)."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8],
                        [0, 180, 0, 256, 0, 256])
    cv2.normalize(hist, hist)
    return hist.flatten()


def minkowski_distances(test_features, train_features, p):
    """Distance between every test sample and every training sample.
    p=1 -> Manhattan, p=2 -> Euclidean, p=3 -> Minkowski."""
    return cdist(test_features, train_features, metric="minkowski", p=p)


def knn_predict(distances, train_labels, k):
    """KNN steps (lecture):
    1) K is given            2) distances are already calculated
    3) take K nearest points 4) count points of each class
    5) assign the class with the most neighbors."""
    predictions = []
    for row in distances:
        nearest = np.argsort(row)[:k]                       # step 3
        votes = Counter(train_labels[nearest])              # step 4
        predictions.append(votes.most_common(1)[0][0])      # step 5
    return np.array(predictions)


def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred) * 100


def evaluate(X_train, y_train, X_test, y_test):
    """Accuracy for every distance function and every K value."""
    results = {}
    for name, p in DISTANCES.items():
        d = minkowski_distances(X_test, X_train, p)
        results[name] = [accuracy(y_test, knn_predict(d, y_train, k))
                         for k in K_VALUES]
    return results


# ------------------------------------------------------------------
# 1. Load dataset
# ------------------------------------------------------------------
images, labels = load_dataset(DATASET_PATH, CATEGORIES, IMG_SIZE)
print("Total Images:", len(images))
for c in CATEGORIES:
    print(f"  {c}: {np.sum(labels == c)} images")

# ------------------------------------------------------------------
# 2. Histogram Equalization
# ------------------------------------------------------------------
equalized_images = [equalize_image(img) for img in images]

gray_before = cv2.cvtColor(images[0], cv2.COLOR_BGR2GRAY)
gray_after = cv2.cvtColor(equalized_images[0], cv2.COLOR_BGR2GRAY)

plt.figure(figsize=(10, 7))
plt.subplot(2, 2, 1)
plt.imshow(cv2.cvtColor(images[0], cv2.COLOR_BGR2RGB))
plt.title("Original Image")
plt.axis("off")
plt.subplot(2, 2, 2)
plt.imshow(cv2.cvtColor(equalized_images[0], cv2.COLOR_BGR2RGB))
plt.title("Equalized Image")
plt.axis("off")
plt.subplot(2, 2, 3)
plt.hist(gray_before.ravel(), bins=256, range=(0, 256), color="gray")
plt.title("Histogram Before")
plt.subplot(2, 2, 4)
plt.hist(gray_after.ravel(), bins=256, range=(0, 256), color="gray")
plt.title("Histogram After")
plt.tight_layout()
plt.savefig("Results/Histogram_Equalization.png")
plt.show()

# ------------------------------------------------------------------
# 3. Feature extraction
# ------------------------------------------------------------------
features_he = np.array([extract_features(i) for i in equalized_images])
features_no_he = np.array([extract_features(i) for i in images])
print("Features Shape:", features_he.shape)

# ------------------------------------------------------------------
# 4. Split data (80% train / 20% test)
# ------------------------------------------------------------------
idx = np.arange(len(labels))
train_idx, test_idx = train_test_split(
    idx, test_size=0.2, random_state=42, stratify=labels)

y_train, y_test = labels[train_idx], labels[test_idx]
print("Training Images:", len(train_idx), "| Testing Images:", len(test_idx))

# ------------------------------------------------------------------
# 5. Accuracy for different K values (with Histogram Equalization)
# ------------------------------------------------------------------
results_he = evaluate(features_he[train_idx], y_train,
                      features_he[test_idx], y_test)

lines = [f"{'K':<4}" + "".join(f"{n:<18}" for n in DISTANCES), "-" * 58]
for i, k in enumerate(K_VALUES):
    lines.append(f"{k:<4}" + "".join(f"{results_he[n][i]:<18.2f}"
                                     for n in DISTANCES))
table_he = "\n".join(lines)
print("\n===== Accuracy (%) for different K - WITH Histogram Equalization =====")
print(table_he)

# best K / distance (tried all values, as the lecture suggests)
best_acc, best_k, best_dist = -1, None, None
for n in DISTANCES:
    for i, k in enumerate(K_VALUES):
        if results_he[n][i] > best_acc:
            best_acc, best_k, best_dist = results_he[n][i], k, n
print(f"\nBest: K = {best_k}, Distance = {best_dist}, "
      f"Accuracy = {best_acc:.2f}%")

# ------------------------------------------------------------------
# 6. Effect of Histogram Equalization (same distance, with vs without)
# ------------------------------------------------------------------
p_best = DISTANCES[best_dist]
d_no = minkowski_distances(features_no_he[test_idx],
                           features_no_he[train_idx], p_best)
acc_no_he = [accuracy(y_test, knn_predict(d_no, y_train, k))
             for k in K_VALUES]
acc_he = results_he[best_dist]

lines = [f"{'K':<4}{'With HE (%)':<16}{'Without HE (%)':<16}", "-" * 36]
for k, a, b in zip(K_VALUES, acc_he, acc_no_he):
    lines.append(f"{k:<4}{a:<16.2f}{b:<16.2f}")
table_cmp = "\n".join(lines)
print(f"\n===== With vs Without Histogram Equalization ({best_dist}) =====")
print(table_cmp)

with open("Results/Accuracy_Results.txt", "w", encoding="utf-8") as f:
    f.write("Accuracy (%) for different K - WITH Histogram Equalization\n")
    f.write(table_he + "\n\n")
    f.write(f"Best: K = {best_k}, Distance = {best_dist}, "
            f"Accuracy = {best_acc:.2f}%\n\n")
    f.write(f"With vs Without Histogram Equalization ({best_dist})\n")
    f.write(table_cmp + "\n")

# ------------------------------------------------------------------
# 7. Accuracy graph
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for n in DISTANCES:
    axes[0].plot(K_VALUES, results_he[n], marker="o", label=n)
axes[0].set_title("Accuracy vs K (with Histogram Equalization)")
axes[0].set_xlabel("K Value")
axes[0].set_ylabel("Accuracy (%)")
axes[0].set_xticks(K_VALUES)
axes[0].grid(True)
axes[0].legend()

axes[1].plot(K_VALUES, acc_he, marker="o", label="With HE")
axes[1].plot(K_VALUES, acc_no_he, marker="s", linestyle="--",
             label="Without HE")
axes[1].set_title(f"Effect of Histogram Equalization ({best_dist})")
axes[1].set_xlabel("K Value")
axes[1].set_ylabel("Accuracy (%)")
axes[1].set_xticks(K_VALUES)
axes[1].grid(True)
axes[1].legend()

plt.tight_layout()
plt.savefig("Results/Accuracy_Graph.png")
plt.show()

# ------------------------------------------------------------------
# 8. Prediction demo (one test image)
# ------------------------------------------------------------------
d_best = minkowski_distances(features_he[test_idx], features_he[train_idx],
                             p_best)
pred = knn_predict(d_best, y_train, best_k)

sample = 0
print("\n===== KNN DEMO =====")
print("Actual Class   :", y_test[sample])
print("Predicted Class:", pred[sample])

plt.figure(figsize=(4, 4))
plt.imshow(cv2.cvtColor(equalized_images[test_idx[sample]], cv2.COLOR_BGR2RGB))
plt.title(f"Actual: {y_test[sample]}\nPredicted: {pred[sample]}  (K={best_k})")
plt.axis("off")
plt.tight_layout()
plt.savefig("Results/Prediction_Demo.png")
plt.show()

print("\nProject Completed Successfully!")
