import os
import json
import numpy as np
from sklearn.model_selection import StratifiedKFold

# 1. Dataset root directory
root_dir = "../UT_data"  # Set your path here

# 2. Read the subject list and labels
all_subjects = sorted([
    d for d in os.listdir(root_dir) 
    if os.path.isdir(os.path.join(root_dir, d)) and (d.startswith("PD") or d.startswith("HC"))
])

labels = np.array([1 if s.startswith("PD") else 0 for s in all_subjects])
subjects = np.array(all_subjects)

# 3. Create folds with StratifiedKFold
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

folds_data = {}
for fold_idx, (train_idx, val_idx) in enumerate(skf.split(subjects, labels)):
    folds_data[f"fold_{fold_idx + 1}"] = {
        "train": subjects[train_idx].tolist(),
        "val": subjects[val_idx].tolist()
    }

# ==========================================
# 4. Save to a JSON file
# ==========================================
output_json_path = "subject_splits.json"
with open(output_json_path, "w", encoding="utf-8") as f:
    json.dump(folds_data, f, ensure_ascii=False, indent=4)

print(f"Fold assignments were successfully saved to {output_json_path}!")


# ==========================================
# 5. Load the file later in the project
# ==========================================
with open(output_json_path, "r", encoding="utf-8") as f:
    loaded_folds = json.load(f)

# Example using the first fold
print("\n--- Loaded sample from Fold 1 ---")
print("Train subjects:", loaded_folds["fold_1"]["train"][:3], "...") # Show the first three
print("Val subjects:", loaded_folds["fold_1"]["val"])
