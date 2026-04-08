import json
import pandas as pd
import os

# File paths
json_path = os.path.join("data", "raw", "kits.json")
output_csv = os.path.join("data", "labels.csv")

# Load metadata
with open(json_path, "r") as f:
    metadata = json.load(f)

rows = []
print("\n🔎 DEBUG OUTPUT:\n")
for entry in metadata:
    patient_id = entry.get("case_id", "UNKNOWN")
    malignant = entry.get("malignant", None)

    if malignant is None:
        print(f"{patient_id} → missing 'malignant' field → Skipped")
        continue

    label = 1 if malignant else 0
    print(f"{patient_id} → Malignant: {malignant} → Label: {label}")
    rows.append([patient_id, label])

# Save to CSV
df = pd.DataFrame(rows, columns=["PatientID", "Label"])
df.sort_values("PatientID", inplace=True)
df.to_csv(output_csv, index=False)

print("\n✅ Correct labels.csv saved at:", output_csv)
