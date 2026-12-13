"""
Image Classification Using K-Nearest Neighbors (KNN) - GUI
-----------------------------------------------------------
Same pipeline as main.py:
    Histogram Equalization -> HSV color-histogram features -> KNN

How to run (from the project folder, next to the Dataset folder):
    python gui.py
"""
import os
import tkinter as tk
from collections import Counter
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk
from scipy.spatial.distance import cdist
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "Dataset")
CATEGORIES = ["Cats", "Dogs", "Birds"]
IMG_SIZE = (64, 64)
K_VALUES = [1, 3, 5, 7, 9, 11]
DISTANCES = {"Euclidean": 2, "Manhattan": 1, "Minkowski (p=3)": 3}


# ------------------------------------------------------------------
# Functions (same logic as main.py)
# ------------------------------------------------------------------
def read_image(path):
    """Read an image (works with any file name, also Arabic names)."""
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def load_dataset(path, categories, size):
    images, labels = [], []
    for category in categories:
        folder = os.path.join(path, category)
        for name in os.listdir(folder):
            img = read_image(os.path.join(folder, name))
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
    """Normalized 8x8x8 HSV color histogram (512 values)."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8],
                        [0, 180, 0, 256, 0, 256])
    cv2.normalize(hist, hist)
    return hist.flatten()


def knn_predict(distances, train_labels, k):
    """Take the K nearest points, count their classes, pick the most common."""
    predictions = []
    for row in distances:
        nearest = np.argsort(row)[:k]
        votes = Counter(train_labels[nearest])
        predictions.append(votes.most_common(1)[0][0])
    return np.array(predictions)


# ------------------------------------------------------------------
# GUI
# ------------------------------------------------------------------
class KNNApp:
    def __init__(self, root):
        self.root = root
        root.title("KNN Image Classifier")
        root.geometry("960x620")
        root.minsize(900, 600)

        self.photos = []          # keep references so images stay visible
        self.load_data()
        self.build_ui()
        self.update_accuracy()

    # ---------------- data ----------------
    def load_data(self):
        if not os.path.isdir(DATASET_PATH):
            messagebox.showerror("Dataset not found",
                                 f"Dataset folder not found:\n{DATASET_PATH}")
            raise SystemExit
        self.images, self.labels = load_dataset(DATASET_PATH, CATEGORIES, IMG_SIZE)
        if len(self.images) == 0:
            messagebox.showerror("Empty dataset", "No images were found.")
            raise SystemExit

        eq_images = [equalize_image(i) for i in self.images]
        self.feat_he = np.array([extract_features(i) for i in eq_images])
        self.feat_no = np.array([extract_features(i) for i in self.images])

        # same split as main.py (80% train / 20% test, random_state=42)
        idx = np.arange(len(self.labels))
        self.train_idx, self.test_idx = train_test_split(
            idx, test_size=0.2, random_state=42, stratify=self.labels)
        self.y_train = self.labels[self.train_idx]
        self.y_test = self.labels[self.test_idx]

    # ---------------- layout ----------------
    def build_ui(self):
        top = ttk.Frame(self.root, padding=10)
        top.pack(fill="x")

        ttk.Label(top, text="K:").grid(row=0, column=0, padx=(0, 4))
        self.k_var = tk.StringVar(value="5")
        k_box = ttk.Combobox(top, textvariable=self.k_var, width=4,
                             values=[str(k) for k in K_VALUES], state="readonly")
        k_box.grid(row=0, column=1, padx=(0, 14))

        ttk.Label(top, text="Distance:").grid(row=0, column=2, padx=(0, 4))
        self.d_var = tk.StringVar(value="Manhattan")
        d_box = ttk.Combobox(top, textvariable=self.d_var, width=16,
                             values=list(DISTANCES), state="readonly")
        d_box.grid(row=0, column=3, padx=(0, 14))

        self.he_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(top, text="Histogram Equalization", variable=self.he_var,
                        command=self.on_settings_change).grid(row=0, column=4, padx=(0, 14))

        ttk.Button(top, text="Choose Image...",
                   command=self.choose_image).grid(row=0, column=5, padx=4)
        ttk.Button(top, text="Random Test Image",
                   command=self.random_test_image).grid(row=0, column=6, padx=4)

        k_box.bind("<<ComboboxSelected>>", lambda e: self.on_settings_change())
        d_box.bind("<<ComboboxSelected>>", lambda e: self.on_settings_change())

        self.acc_label = ttk.Label(self.root, text="", font=("Segoe UI", 10, "italic"))
        self.acc_label.pack(fill="x", padx=12)

        # images
        mid = ttk.Frame(self.root, padding=10)
        mid.pack(fill="x")
        self.panel_in, self.cap_in = self.make_panel(mid, 0, "Input image")
        self.panel_eq, self.cap_eq = self.make_panel(mid, 1, "After Histogram Equalization")

        # result
        res = ttk.Frame(mid)
        res.grid(row=0, column=2, padx=30, sticky="n")
        self.result_label = ttk.Label(res, text="Choose an image to classify",
                                      font=("Segoe UI", 16, "bold"), wraplength=300)
        self.result_label.pack(anchor="w", pady=(20, 8))
        self.detail_label = ttk.Label(res, text="", font=("Segoe UI", 11),
                                      justify="left", wraplength=300)
        self.detail_label.pack(anchor="w")

        # neighbors
        ttk.Label(self.root, text="Nearest neighbors (the K most similar training images)",
                  font=("Segoe UI", 11, "bold")).pack(anchor="w", padx=12, pady=(10, 0))
        self.nb_frame = ttk.Frame(self.root, padding=10)
        self.nb_frame.pack(fill="x")

    def make_panel(self, parent, col, title):
        frame = ttk.Frame(parent)
        frame.grid(row=0, column=col, padx=10)
        ttk.Label(frame, text=title, font=("Segoe UI", 10, "bold")).pack()
        panel = ttk.Label(frame, relief="solid")
        panel.pack(pady=4)
        caption = ttk.Label(frame, text="")
        caption.pack()
        return panel, caption

    # ---------------- helpers ----------------
    def to_photo(self, bgr, size):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb).resize(size, Image.NEAREST)
        photo = ImageTk.PhotoImage(img)
        self.photos.append(photo)
        return photo

    def settings(self):
        return int(self.k_var.get()), DISTANCES[self.d_var.get()], self.he_var.get()

    def train_features(self, use_he):
        feats = self.feat_he if use_he else self.feat_no
        return feats[self.train_idx], feats[self.test_idx]

    def update_accuracy(self):
        k, p, use_he = self.settings()
        X_train, X_test = self.train_features(use_he)
        d = cdist(X_test, X_train, metric="minkowski", p=p)
        pred = knn_predict(d, self.y_train, k)
        acc = np.mean(pred == self.y_test) * 100
        he_text = "with" if use_he else "without"
        self.acc_label.config(
            text=f"Test accuracy for K = {k}, {self.d_var.get()} distance, "
                 f"{he_text} Histogram Equalization:  {acc:.2f}%  "
                 f"({len(self.y_test)} test images)")

    # ---------------- actions ----------------
    def on_settings_change(self):
        self.update_accuracy()
        if getattr(self, "current_image", None) is not None:
            self.classify(self.current_image, self.current_display, self.current_actual)

    def choose_image(self):
        path = filedialog.askopenfilename(
            title="Choose an image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp"), ("All files", "*.*")])
        if not path:
            return
        img = read_image(path)
        if img is None:
            messagebox.showerror("Error", "Could not read this image.")
            return
        small = cv2.resize(img, IMG_SIZE)
        # show the original image in a larger size, keeping its shape
        h, w = img.shape[:2]
        scale = 220 / max(h, w)
        display = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))))
        self.classify(small, display, None)

    def random_test_image(self):
        i = np.random.randint(len(self.test_idx))
        small = self.images[self.test_idx[i]]
        self.classify(small, cv2.resize(small, (220, 220), interpolation=cv2.INTER_NEAREST),
                      self.y_test[i])

    def classify(self, small, display, actual):
        self.current_image, self.current_display, self.current_actual = small, display, actual
        k, p, use_he = self.settings()
        self.photos = []

        processed = equalize_image(small) if use_he else small
        feature = extract_features(processed)
        X_train, _ = self.train_features(use_he)

        d = cdist([feature], X_train, metric="minkowski", p=p)
        prediction = knn_predict(d, self.y_train, k)[0]
        nearest = np.argsort(d[0])[:k]
        votes = Counter(self.y_train[nearest])

        # images
        self.panel_in.config(image=self.to_photo(display, (display.shape[1], display.shape[0])))
        self.cap_in.config(text="Original")
        self.panel_eq.config(image=self.to_photo(processed, (220, 220)))
        self.cap_eq.config(text="Equalized" if use_he else "No equalization")

        # result
        self.result_label.config(text=f"Predicted class: {prediction}")
        vote_text = ", ".join(f"{c}: {n}" for c, n in votes.most_common())
        detail = f"Votes among {k} neighbors  ->  {vote_text}"
        if actual is not None:
            verdict = "Correct" if actual == prediction else "Wrong"
            detail += f"\nActual class: {actual}  ({verdict})"
        self.detail_label.config(text=detail)

        # neighbors
        for w in self.nb_frame.winfo_children():
            w.destroy()
        for rank, j in enumerate(nearest, start=1):
            cell = ttk.Frame(self.nb_frame)
            cell.pack(side="left", padx=4)
            img = self.images[self.train_idx[j]]
            lbl = ttk.Label(cell, image=self.to_photo(img, (72, 72)), relief="solid")
            lbl.pack()
            ttk.Label(cell, text=f"{rank}. {self.y_train[j]}").pack()
            ttk.Label(cell, text=f"d = {d[0][j]:.3f}", font=("Segoe UI", 8)).pack()


if __name__ == "__main__":
    root = tk.Tk()
    KNNApp(root)
    root.mainloop()
