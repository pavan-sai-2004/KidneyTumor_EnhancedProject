import os
import sys
import pandas as pd
import SimpleITK as sitk
from tqdm import tqdm

# --- PyRadiomics import (handles both layouts) ---
try:
    from radiomics.featureextractor import RadiomicsFeatureExtractor
except Exception:
    from radiomics import featureextractor
    RadiomicsFeatureExtractor = featureextractor.RadiomicsFeatureExtractor

# -------------------
# PATHS (Windows-safe)
# -------------------
HERE = os.path.dirname(os.path.abspath(__file__))                  # .../KidneyTumor_EnhancedProject/base_model
ROOT = os.path.dirname(HERE)                                       # .../KidneyTumor_EnhancedProject
RAW_DATA_DIR = r"C:\KidneyTumor_EnhancedProject\data\raw"          # .../data/raw
OUTPUT_CSV = os.path.join(ROOT, "data", "radiomics_features.csv")  # .../data/radiomics_features.csv

# -------------------
# PyRadiomics settings
# -------------------
params = {
    "binWidth": 25,
    "resampledPixelSpacing": None,   # don't resample PNG stack
    "interpolator": "sitkBSpline",
    "label": 1                       # PyRadiomics expects label=1 in mask
}
extractor = RadiomicsFeatureExtractor(**params)
extractor.enableAllFeatures()
# You can enable more image types if desired:
# extractor.enableImageTypes(Original={}, Wavelet={})

def _png_to_sitk(path, pixel_type):
    """Read a single PNG to SimpleITK image."""
    return sitk.ReadImage(path, pixel_type)

def _make_tumor_mask(mask_img):
    """
    Convert segmentation PNG (values usually 0,127,254) to a binary tumor mask:
    - 0   -> background
    - 127 -> kidney
    - 254 -> tumor
    Keep tumor only, mapped to 1.
    """
    arr = sitk.GetArrayFromImage(mask_img)
    # Normalize labels
    arr[arr == 127] = 1
    arr[arr == 254] = 2
    tumor = (arr == 2).astype("uint8")
    out = sitk.GetImageFromArray(tumor)
    out.CopyInformation(mask_img)  # keep spacing/origin if present
    return out

def process_case(case_dir):
    """
    Extract slice-wise radiomics, return a list of numeric dicts for this case.
    """
    imaging_dir = os.path.join(case_dir, "imaging")
    mask_dir = os.path.join(case_dir, "segmentation")

    if not (os.path.isdir(imaging_dir) and os.path.isdir(mask_dir)):
        return []

    features_list = []
    img_files = sorted([f for f in os.listdir(imaging_dir) if f.lower().endswith(".png")])

    for fname in img_files:
        img_path = os.path.join(imaging_dir, fname)
        msk_path = os.path.join(mask_dir, fname)
        if not os.path.exists(msk_path):
            continue

        # Load image & mask
        try:
            img = _png_to_sitk(img_path, sitk.sitkFloat32)
            raw_mask = _png_to_sitk(msk_path, sitk.sitkUInt8)
            mask = _make_tumor_mask(raw_mask)

            # Skip slices with no tumor
            if sitk.GetArrayFromImage(mask).sum() == 0:
                continue

            result = extractor.execute(img, mask)

            # Keep only numeric values (flatten)
            clean = {}
            for k, v in result.items():
                if isinstance(v, (int, float)):
                    clean[k] = float(v)
            if clean:
                features_list.append(clean)
        except Exception as e:
            print(f"[WARN] {os.path.basename(case_dir)} / {fname}: {e}", file=sys.stderr)
            continue

    return features_list

def main():
    if not os.path.isdir(RAW_DATA_DIR):
        print(f"[ERROR] RAW_DATA_DIR not found: {RAW_DATA_DIR}")
        sys.exit(1)

    all_rows = []

    cases = [d for d in sorted(os.listdir(RAW_DATA_DIR)) if d.startswith("case_")]
    for case in tqdm(cases, desc="Extracting radiomics"):
        case_dir = os.path.join(RAW_DATA_DIR, case)
        if not os.path.isdir(case_dir):
            continue

        feats = process_case(case_dir)
        if not feats:  # no valid slices / no tumor present
            continue

        # Aggregate slice-level features to patient-level (mean)
        df_case = pd.DataFrame(feats)

        # Ensure purely numeric (defensive)
        df_case = df_case.apply(pd.to_numeric, errors="coerce")

        df_mean = df_case.mean(axis=0, numeric_only=True)
        df_mean = df_mean.to_dict()
        df_mean["case_id"] = case

        all_rows.append(df_mean)

    if not all_rows:
        print("[WARN] No features extracted for any case.")
        return

    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    out_df = pd.DataFrame(all_rows)
    # Move case_id to first column
    cols = ["case_id"] + [c for c in out_df.columns if c != "case_id"]
    out_df = out_df[cols]
    out_df.to_csv(OUTPUT_CSV, index=False)
    print(f"[OK] Radiomics features saved: {OUTPUT_CSV}")

if __name__ == "__main__":
    main()
