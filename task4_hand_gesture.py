# Task 04: Hand gesture recognition (HOG features + SVM)
from pathlib import Path
import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from skimage.feature import hog
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

ROOT = Path("/kaggle/input" if Path("/kaggle/input").exists() else ".")

# Folder layout: <person 00-09>/<gesture, e.g. 01_palm>/<image>.png
# Keying by person, gesture and file name skips duplicate copies of the data.
files = {}
for folder, _, names in os.walk(ROOT):
    folder = Path(folder)
    person, gesture = folder.parent.name, folder.name
    if person.isdigit() and gesture[:2].isdigit():
        for name in names:
            if name.endswith(".png"):
                files[(person, gesture, name)] = folder / name
keys = sorted(files)
print("Images found:", len(keys))


def features(path):
    img = Image.open(path).convert("L").resize((128, 64))
    return hog(np.array(img), orientations=9, pixels_per_cell=(8, 8),
               cells_per_block=(2, 2))


X = np.array([features(files[k]) for k in keys], dtype=np.float32)
y = np.array([k[1].split("_", 1)[1] for k in keys])
people = np.array([k[0] for k in keys])

# Test on people the model has never seen
test = np.isin(people, sorted(set(people))[-2:])
model = LinearSVC(C=1.0).fit(X[~test], y[~test])
pred = model.predict(X[test])

print(f"Accuracy on unseen people: {accuracy_score(y[test], pred):.1%}")
print(classification_report(y[test], pred))

fig, ax = plt.subplots(figsize=(9, 8))
ConfusionMatrixDisplay.from_predictions(y[test], pred, ax=ax, xticks_rotation=45)
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.show()

test_paths = [files[k] for k, t in zip(keys, test) if t]
chosen = np.random.default_rng(42).choice(len(pred), min(8, len(pred)), replace=False)
fig, axes = plt.subplots(2, 4, figsize=(14, 5))
for ax, i in zip(axes.flat, chosen):
    ax.imshow(Image.open(test_paths[i]), cmap="gray")
    ax.set_title(f"Predicted: {pred[i]}\nActual: {y[test][i]}")
    ax.axis("off")
plt.tight_layout()
plt.savefig("sample_predictions.png", dpi=100)
plt.show()
