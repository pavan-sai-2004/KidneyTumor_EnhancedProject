import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
from tqdm import tqdm
import numpy as np
import pandas as pd

# -------------------
# PATHS
# -------------------
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW_DATA_DIR = os.path.join(ROOT, "data", "raw")                 # .../data/raw
OUTPUT_CSV = os.path.join(ROOT, "data", "cnn_features.csv")      # .../data/cnn_features.csv

# -------------------
# CNN Model (Feature Extractor)
# -------------------
class CNNFeatureExtractor(nn.Module):
    def __init__(self, backbone="resnet18", pretrained=True):
        super().__init__()
        if backbone == "resnet18":
            base = models.resnet18(pretrained=pretrained)
            self.feature_dim = base.fc.in_features
            self.backbone = nn.Sequential(*list(base.children())[:-1])  # remove FC
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

    def forward(self, x):
        feats = self.backbone(x)     # [B, feature_dim, 1, 1]
        feats = feats.view(feats.size(0), -1)
        return feats

# -------------------
# Preprocessing
# -------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

def load_image(path):
    """Load PNG slice and convert to RGB"""
    img = Image.open(path).convert("RGB")
    return transform(img)

# -------------------
# Process one case
# -------------------
def process_case(model, device, case_dir):
    imaging_dir = os.path.join(case_dir, "imaging")
    if not os.path.isdir(imaging_dir):
        return None

    img_files = sorted([f for f in os.listdir(imaging_dir) if f.lower().endswith(".png")])
    if not img_files:
        return None

    features = []
    for fname in img_files:
        img_path = os.path.join(imaging_dir, fname)
        try:
            tensor = load_image(img_path).unsqueeze(0).to(device)  # [1, 3, 224, 224]
            with torch.no_grad():
                feat = model(tensor).cpu().numpy().squeeze()
            features.append(feat)
        except Exception as e:
            print(f"[WARN] {os.path.basename(case_dir)} / {fname}: {e}", file=sys.stderr)
            continue

    if not features:
        return None

    # Average slice-level features → case-level vector
    features = np.array(features)
    mean_feat = features.mean(axis=0)
    return mean_feat

# -------------------
# Main
# -------------------
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNNFeatureExtractor(backbone="resnet18", pretrained=True).to(device)
    model.eval()

    all_rows = []
    cases = [d for d in sorted(os.listdir(RAW_DATA_DIR)) if d.startswith("case_")]
    for case in tqdm(cases, desc="Extracting CNN features"):
        case_dir = os.path.join(RAW_DATA_DIR, case)
        feat_vec = process_case(model, device, case_dir)
        if feat_vec is not None:
            row = {"case_id": case}
            # store each dimension as separate column
            for i, val in enumerate(feat_vec):
                row[f"feat_{i}"] = val
            all_rows.append(row)

    if not all_rows:
        print("[WARN] No CNN features extracted.")
        return

    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    df = pd.DataFrame(all_rows)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"[OK] CNN features saved: {OUTPUT_CSV}")

if __name__ == "__main__":
    main()
