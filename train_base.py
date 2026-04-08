import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA_DIR = os.path.join(ROOT, "data")
RAD_CSV = os.path.join(DATA_DIR, "radiomics_features.csv")
CNN_CSV = os.path.join(DATA_DIR, "cnn_features.csv")

def run_script(script_path):
    """Run a Python script as subprocess"""
    print(f"[INFO] Running {script_path} ...")
    result = subprocess.run([sys.executable, script_path], capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[ERROR] {script_path} failed:\n{result.stderr}")
    else:
        print(result.stdout)

def main():
    # Step 1: Radiomics features
    if not os.path.exists(RAD_CSV):
        run_script(os.path.join(HERE, "radiomics_extractor.py"))
    else:
        print("[INFO] Radiomics features already exist.")

    # Step 2: CNN features
    if not os.path.exists(CNN_CSV):
        run_script(os.path.join(HERE, "cnn_model.py"))
    else:
        print("[INFO] CNN features already exist.")

    # Step 3: Fusion model
    run_script(os.path.join(HERE, "fusion_model.py"))

if __name__ == "__main__":
    main()
