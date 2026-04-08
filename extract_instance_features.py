# rl_agent/extract_instance_features.py
import os
import torch
import numpy as np
from tqdm import tqdm
from mil_model.feature_extractor import FeatureExtractor

BAGS_DIR = r"C:\KidneyTumor_EnhancedProject\data\mil_bags"
OUT_DIR = r"C:\KidneyTumor_EnhancedProject\data\instance_features"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(OUT_DIR, exist_ok=True)

def extract_all(batch_size=64):
    print("Device:", DEVICE)
    model = FeatureExtractor().to(DEVICE)
    model.eval()
    bag_files = sorted([f for f in os.listdir(BAGS_DIR) if f.endswith(".npy")])

    with torch.no_grad():
        for bag_file in tqdm(bag_files, desc="Extracting features"):
            case_id = os.path.splitext(bag_file)[0]
            out_path = os.path.join(OUT_DIR, f"{case_id}_feats.npy")
            if os.path.exists(out_path):
                continue  # skip existing

            bag = np.load(os.path.join(BAGS_DIR, bag_file))  # (N, H, W)
            # Normalize / to float32
            bag = bag.astype(np.float32) / 255.0

            N = bag.shape[0]
            feats = []
            # process in chunks
            for i in range(0, N, batch_size):
                chunk = bag[i:i+batch_size]  # (b, H, W)
                # to tensor [b,1,H,W] -> repeat channels
                x = torch.tensor(chunk, dtype=torch.float32).unsqueeze(1).to(DEVICE)
                if x.shape[1] == 1:
                    x = x.repeat(1,3,1,1)
                f = model(x)  # [b, 512]
                feats.append(f.cpu().numpy())
            feats = np.concatenate(feats, axis=0)  # [N, 512]
            np.save(out_path, feats)
    print("Done. Features saved to", OUT_DIR)

if __name__ == "__main__":
    extract_all()
