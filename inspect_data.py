import os
import numpy as np
import pandas as pd

print("\n=== ROOT DIRECTORY CHECK ===")
print(os.getcwd())

print("\n=== ARCHIVE WALK ===")
for root, dirs, files in os.walk("archive"):
    print(f"\nPATH: {root}")
    print("DIRS:", dirs)
    print("FILES:", files)

print("\n=== LOCATING TRAIN / TEST DIRECTORIES ===")
train_dir = "archive/data/data/train"
test_dir = "archive/data/data/test"

print("Train dir exists:", os.path.exists(train_dir))
print("Test dir exists:", os.path.exists(test_dir))

print("\n=== LISTING TRAIN FILES ===")
train_files = sorted([f for f in os.listdir(train_dir) if f.endswith(".npy")])
print("Train file count:", len(train_files))
print("Train sample:", train_files[:10])

print("\n=== LISTING TEST FILES ===")
test_files = sorted([f for f in os.listdir(test_dir) if f.endswith(".npy")])
print("Test file count:", len(test_files))
print("Test sample:", test_files[:10])

print("\n=== INSPECTING ONE TRAIN FILE ===")
sample_train = train_files[0]
x = np.load(os.path.join(train_dir, sample_train))

print("File:", sample_train)
print("Shape:", x.shape)
print("Dtype:", x.dtype)
print("Min:", x.min())
print("Max:", x.max())

print("\n=== CHECKING FEATURE DIMENSION CONSISTENCY (TRAIN) ===")
feature_dims = set()
for f in train_files[:20]:
    arr = np.load(os.path.join(train_dir, f))
    feature_dims.add(arr.shape[1])
print("Unique feature dimensions:", feature_dims)

print("\n=== INSPECTING ONE TEST FILE ===")
sample_test = test_files[0]
y = np.load(os.path.join(test_dir, sample_test))

print("File:", sample_test)
print("Shape:", y.shape)
print("Dtype:", y.dtype)
print("Min:", y.min())
print("Max:", y.max())

print("\n=== CHECKING FEATURE DIMENSION CONSISTENCY (TEST) ===")
test_feature_dims = set()
for f in test_files[:20]:
    arr = np.load(os.path.join(test_dir, f))
    test_feature_dims.add(arr.shape[1])
print("Unique test feature dimensions:", test_feature_dims)

print("\n=== LOADING LABELED ANOMALIES CSV ===")
labels_path = "archive/labeled_anomalies.csv"
labels = pd.read_csv(labels_path)

print("Labels shape:", labels.shape)
print("Label columns:", list(labels.columns))
print("\nLabel head:")
print(labels.head())

print("\n=== LABEL FILE COVERAGE CHECK ===")
if "filename" in labels.columns:
    labeled_files = set(labels["filename"].unique())
    test_file_set = set(test_files)
    print("Unique labeled files:", len(labeled_files))
    print("Total test files:", len(test_file_set))
    print("Unlabeled test files:", len(test_file_set - labeled_files))
else:
    print("No 'filename' column found — inspect manually")

print("\n=== CHECKING NON-SIGNAL FILES ===")
print(os.listdir("archive/data/data"))

print("\n=== INSPECTION COMPLETE ===")
