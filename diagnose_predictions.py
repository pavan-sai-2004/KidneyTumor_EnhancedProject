# diagnose_predictions.py (timed version)
import os, sys, time, json
import numpy as np, torch, pandas as pd
from pathlib import Path
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

# try import your model
try:
    from mil_model.attention_mil_model import AttentionMIL
    print("Imported AttentionMIL")
except Exception as e:
    print("Import error:", e)
    raise

MODEL_PATH = PROJECT_ROOT / "mil_model" / "best_mil_model.pth"
BAGS_DIR = PROJECT_ROOT / "data" / "mil_bags"
LABELS_CSV = PROJECT_ROOT / "data" / "labels.csv"

def safe_load(model, path):
    state = torch.load(path, map_location='cpu')
    if isinstance(state, dict):
        for key in ("state_dict","model_state_dict","model"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break
    new_state = {}
    for k,v in state.items():
        new_state[k.replace("module.","")] = v
    model.load_state_dict(new_state, strict=False)
    return model

def load_bag_np(path):
    arr = np.load(path)
    # ensure shape (N,3,H,W) with floats 0..1
    if arr.ndim == 3:               # (N,H,W)
        arr = arr[:, None, :, :]
    if arr.shape[1] == 1:           # (N,1,H,W) -> replicate to 3 channels
        arr = np.repeat(arr, 3, axis=1)
    if arr.dtype != np.float32:
        arr = arr.astype('float32') / 255.0
    return arr

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# prepare model
model = AttentionMIL(input_dim=512, hidden_dim=128, num_classes=2).to(device)
if MODEL_PATH.exists():
    try:
        safe_load(model, str(MODEL_PATH))
        print("Loaded model weights from", MODEL_PATH)
    except Exception as e:
        print("Warning: model load problem:", e)
model.eval()

df = pd.read_csv(LABELS_CSV)
# accept common header variants
if "PatientID" in df.columns and "Label" in df.columns:
    df = df.rename(columns={"PatientID":"case_id","Label":"label"})
elif "case_id" in df.columns and "malignant" in df.columns:
    df = df.rename(columns={"malignant":"label"})
elif "case_id" in df.columns and "Label" in df.columns:
    df = df.rename(columns={"Label":"label"})
else:
    print("Unhandled CSV columns:", list(df.columns))
    # attempt fallback: assume first col case id, second label
    df.columns = ["case_id","label"]

case_list = [str(p) for p in (BAGS_DIR.glob("*.npy"))]
case_list = sorted(case_list)

results = []
start_total = time.time()
for i, path in enumerate(case_list, 1):
    case_name = Path(path).stem
    t0 = time.time()
    arr = load_bag_np(path)   # (N,3,H,W) float32
    # convert to torch and move once (batch all slices)
    with torch.no_grad():
        t = torch.from_numpy(arr).to(device)   # (N,3,H,W)
        # call model once per bag (attention model expects bag)
        logits, yhat, attn = model(t)          # NOTE: model must accept (N,3,H,W)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        pred = int(probs.argmax())
    t1 = time.time()
    elapsed = t1 - t0
    results.append({"case": case_name, "pred": pred, "probs": probs.tolist(), "time_s": elapsed, "num_slices": int(arr.shape[0])})
    print(f"[{i}/{len(case_list)}] {case_name} | slices={arr.shape[0]:4d} | pred={pred} | time={elapsed:.2f}s")
    # free memory
    del t, logits, yhat, attn
    torch.cuda.empty_cache()

tot = time.time() - start_total
avg = sum(r["time_s"] for r in results)/len(results) if results else 0
print("\nDone. Cases:", len(results))
print(f"Total elapsed: {tot:.1f}s | Avg per case: {avg:.2f}s")
# save output
with open("diagnose_timing.json", "w") as f:
    json.dump(results, f, indent=2)
print("Saved diagnose_timing.json")
