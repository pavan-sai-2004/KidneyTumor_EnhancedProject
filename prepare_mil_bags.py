import os
import numpy as np
import cv2
from tqdm import tqdm

raw_data_dir = os.path.join("data", "raw")
bags_output_dir = os.path.join("data", "mil_bags")
os.makedirs(bags_output_dir, exist_ok=True)

# Loop through each case
case_dirs = [d for d in os.listdir(raw_data_dir) if d.startswith("case_")]

for case_id in tqdm(case_dirs, desc="Processing Cases"):
    case_path = os.path.join(raw_data_dir, case_id, "imaging")  # <-- fixed path
    if not os.path.exists(case_path):
        print(f"⚠️ Missing imaging folder for {case_id}, skipping.")
        continue

    slice_files = sorted([f for f in os.listdir(case_path) if f.endswith(".png")])
    slices = []

    for fname in slice_files:
        path = os.path.join(case_path, fname)

        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"⚠️ Skipping unreadable image: {path}")
            continue

        img = cv2.resize(img, (224, 224))
        img = img.astype(np.float32) / 255.0
        slices.append(img)

    if len(slices) == 0:
        print(f"⚠️ Skipping {case_id} (no valid slices found)")
        continue

    bag = np.stack(slices)
    output_path = os.path.join(bags_output_dir, f"{case_id}.npy")
    np.save(output_path, bag)

print("\n✅ MIL Bags successfully saved to:", bags_output_dir)
