import numpy as np
import pandas as pd
# import xgboost as xgb
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix
import shap
import matplotlib.pyplot as plt
import xgboost as xgb
import os
import argparse
import json


def build_parser():
    parser = argparse.ArgumentParser(description="Plot runner")
    #-----models------
    parser.add_argument("--models", type=json.loads, help='map to models: folder_name: model_key')

    # --- paths ---
    parser.add_argument("--out_dir",          default="output/xgboost", help='output directory for saving results')
    parser.add_argument("--base_dir",         default="output/test_samples", help='dir to test samples (runs) root folder')
    parser.add_argument("--train_root",          default='../UT_data/train', help='dir to train data root folder')
    parser.add_argument("--test_root",          default='../UT_data/test', help='dir to test data root folder')

    # --- scalars ---
    parser.add_argument("--numAU",     type=int, default=25)
    parser.add_argument("--num_seed",  type=int, default=5)

    parser.add_argument('--analyze_models', action='store_true', default=False, help='flag to determin if you want to analyze models or not')

    parser.add_argument('--extract_au_weights', action='store_true', default=False, help='flag to determin if you want to extract au weights or not')
    parser.add_argument("--beta",  type=float, default=0.5, help='ratio of SHAP vs. gain: how much importance should be given to SHAP')
    parser.add_argument("--w_min",  type=float, default=3, help='min value of au weights')
    parser.add_argument("--w_max",  type=float, default=12, help='max value of au weights')
    parser.add_argument("--w_eye",  type=float, default=0, help='special value for eye weights')

    parser.add_argument("--w_name",  type=str, default='', help='name to assign to au weights files')

    return parser

def predict_metrics(model, x, y):
    y_pred = model.predict(x)
    y_prob = model.predict_proba(x)[:, 1]
    
    acc = accuracy_score(y, y_pred)
    prec = precision_score(y, y_pred, zero_division=0)
    rec = recall_score(y, y_pred, zero_division=0)
    f1 = f1_score(y, y_pred, zero_division=0)
    auc = roc_auc_score(y, y_prob)
    
    # 5. Log metrics to MLflow
    result = {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "auc": auc
    }
    return result, y_prob

def group(df, feature_cols):
    df['subject_id'] = df['name'].str.extract(r'((?:PD|HC)-S\d+)')
    df_subject = (
        df.groupby('subject_id', as_index=False)
        .agg({
            **{col: 'mean' for col in feature_cols},
            'label': 'first'
        })
    )
    return df_subject

def extract_au_weights(model, X_tr, X_te, args):
    ## find critical AUs and AU weights
    AU_NAMES = [
        "AU1 (Inner brow raiser)",
        "AU2 (Outer brow raiser)",
        "AU4 (Brow lowerer)",
        "AU5 (Upper lid raiser)",
        "AU6 (Cheek raiser)",
        "AU7 (Lid tightener)",
        "AU9 (Nose wrinkler)",
        "AU10 (Upper lip raiser)",
        "AU11 (Nasolabial deepener)",
        "AU12 (Lip corner puller)",
        "AU13 (Sharp lip puller)",
        "AU14 (Dimpler)",
        "AU15 (Lip corner depressor)",
        "AU16 (Lower lip depressor)",
        "AU17 (Chin raiser)",
        "AU18 (Lip pucker)",
        "AU19 (Tongue show)",
        "AU20 (Lip stretcher)",
        "AU22 (Lip funneler)",
        "AU23 (Lip tightener)",
        "AU24 (Lip pressor)",
        "AU25 (Lips part)",
        "AU26 (Jaw drop)",
        "AU27 (Mouth stretch)",
        "AU32 (Lip bite)",
    ]

    FEATURE_MAP = {f"f{i}": AU_NAMES[i] for i in range(args.numAU)}


    fig, ax = plt.subplots(figsize=(11, 8))
    xgb.plot_importance(
        model,
        importance_type="gain",  # or 'weight'
        max_num_features=args.numAU,
        ax=ax,
        height=0.6,
        color="#1b9e77",
    )

    # Replace f0..f24 labels with actual AU names
    y_labels = [label.get_text() for label in ax.get_yticklabels()]
    new_labels = [FEATURE_MAP.get(lbl, lbl) for lbl in y_labels]
    ax.set_yticklabels(new_labels, fontsize=10)

    ax.set_title("Feature Importance (Gain) for PD vs HC", fontsize=13, weight="bold")
    ax.set_xlabel("Gain", fontsize=11)
    ax.set_ylabel("Action Units (OpenGraphAU)", fontsize=11)
    plt.tight_layout()
    plt.savefig(f"{args.out_dir}/xgb_feature_importance.png", dpi=300)
    plt.close()

    if isinstance(X_tr, pd.DataFrame):
        X_tr_named = X_tr.copy()
        X_tr_named.columns = AU_NAMES[: X_tr.shape[1]]
    else:
        X_tr_named = pd.DataFrame(X_tr, columns=AU_NAMES[: X_tr.shape[1]])

    if isinstance(X_te, pd.DataFrame):
        X_te_named = X_te.copy()
        X_te_named.columns = AU_NAMES[: X_te.shape[1]]
    else:
        X_te_named = pd.DataFrame(X_te, columns=AU_NAMES[: X_te.shape[1]])

    # 1. Create the explainer and calculate SHAP values
    explainer = shap.Explainer(model.predict_proba, X_tr_named)
    shap_values = explainer(X_te_named)

    # Select the positive class (PD = class 1)
    if len(shap_values.shape) == 3:  # Dimensions: [samples, features, classes]
        shap_vals_pd = shap_values[:, :, 1]
    else:
        shap_vals_pd = shap_values

    # Ensure feature names are assigned to the SHAP values object
    shap_vals_pd.feature_names = AU_NAMES[: shap_vals_pd.shape[1]]

    # 2. Plot and save the bar chart
    plt.figure(figsize=(11, 7))
    shap.plots.bar(shap_vals_pd, show=False, max_display=15)
    plt.title("Top AU Features Importance (SHAP - Class PD)", fontsize=13, weight="bold")
    plt.tight_layout()
    plt.savefig(
        f"{args.out_dir}/shap_importance_bar.png", dpi=300, bbox_inches="tight"
    )
    plt.close()

    # 3. Plot and save the beeswarm chart
    plt.figure(figsize=(11, 7))
    shap.plots.beeswarm(shap_vals_pd, show=False, max_display=15)
    plt.title("AU Impact on PD Prediction (SHAP Beeswarm)", fontsize=13, weight="bold")
    plt.tight_layout()
    plt.savefig(f"{args.out_dir}/shap_beeswarm.png", dpi=300, bbox_inches="tight")
    plt.close()

    # ==========================================
    # Calculate the weight vector and save it to a file
    # ==========================================
    # 1. Extract raw gain values
    booster = model.get_booster() if hasattr(model, "get_booster") else model
    raw_gain_dict = booster.get_score(importance_type="gain")

    gain_vals = np.array(
        [
            raw_gain_dict.get(f"f{i}", raw_gain_dict.get(name, 0.0))
            for i, name in enumerate(AU_NAMES)
        ]
    )

    # 2. Extract raw SHAP values (mean absolute value over the test data)
    shap_vals = np.mean(np.abs(shap_vals_pd.values), axis=0)

    # 3. Normalize to the range [0, 1]
    norm_gain = (gain_vals - gain_vals.min()) / (
        gain_vals.max() - gain_vals.min() + 1e-8
    )
    norm_shap = (shap_vals - shap_vals.min()) / (
        shap_vals.max() - shap_vals.min() + 1e-8
    )

    # 4. Combine linearly (65% SHAP and 35% gain) and map to [3, 12]
    # w_min, w_max, beta = 3.0, 12.0, 0.65
    
    combined_score = args.beta * norm_shap + (1.0 - args.beta) * norm_gain
    au_weights_float = args.w_min + (args.w_max - args.w_min) * combined_score
    au_weights_int = np.round(au_weights_float).astype(int)
    if args.w_eye:
        au_weights_int[3] = args.w_eye
        au_weights_int[5] = args.w_eye
    # 5. Save the vector to a text file (one line of space-separated numbers)
    weight_str = " ".join(map(str, au_weights_int))
    with open(f"{args.out_dir}/au_weights_{args.w_name}.txt", "w") as f:
        f.write(weight_str + "\n")

    # Save a more complete version with each AU name
    with open(f"{args.out_dir}/au_weights_detailed_{args.w_name}.txt", "w") as f:
        for i, name in enumerate(AU_NAMES):
            f.write(
                f"{name:30s} -> Float: {au_weights_float[i]:.4f} | Final_Int: {au_weights_int[i]}\n"
            )
        f.write("\nVector String:\n" + weight_str + "\n")

    # Save the NumPy array for direct loading with np.load
    np.save(f'{args.out_dir}/au_weights_{args.w_name}.npy', au_weights_int)

    print("weight vector saved:")
    print("Vector:", weight_str)

def train(root_dir='../UT_data/train'):
    train_path = os.path.join(root_dir, 'test_features.csv')
    df_train = pd.read_csv(train_path)

    feature_cols = [c for c in df_train.columns if c not in ('name', 'label') and 'AU' in c]

    df_train_subject = group(df_train, feature_cols)

    X_tr = df_train_subject[feature_cols].values
    y_tr = df_train_subject['label'].values


    model = XGBClassifier(
        n_estimators=300,
        learning_rate=0.03,
        max_depth=3,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_tr, y_tr)

    return model, X_tr

def test(model, data_type=None, swap_model=None, root_dir = '../UT_data/test'):
    test_path = os.path.join(root_dir, 'test_features.csv')
    df_test = pd.read_csv(test_path)
    feature_cols = [c for c in df_test.columns if c not in ('name', 'label') and 'AU' in c]

    df_test_subject = group(df_test, feature_cols)
    X_te = df_test_subject[feature_cols].values
    y_te = df_test_subject['label'].values

    test_subjects = df_test_subject['subject_id'].values
    result, score = predict_metrics(model, X_te, y_te)
    row_result = {'data': data_type, 'swap_model':swap_model,
    **result
    }

    row_score = {'data':  data_type, 'swap_model': swap_model}
    for i, n in enumerate(test_subjects):
        row_score[n] = score[i]
    
    return row_result, row_score , X_te

if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    pd_results = [] 
    pd_scores = []   

    # train
    model, x_tr = train(root_dir=args.train_root)

    result, _ , _ = test(model, data_type='real_train', swap_model='real_train', root_dir=args.train_root)
    pd_results.append(result)

    #test
    result, score, x_te = test(model, data_type='real_test', swap_model='real_test', root_dir=args.test_root)
    pd_results.append(result)
    pd_scores.append(score)

    if args.extract_au_weights:
        extract_au_weights(model, x_tr, x_te, args)
        

    if args.analyze_models:
        models = args.models

        all_folders = os.listdir(args.base_dir)
        for s in range(1, args.num_seed):
            for m, k in models.items():
                target_folder_prefix = f"{m}{s}"
                
                for folder in all_folders:
                    if folder.lower().startswith(target_folder_prefix.lower()):
                        data_root = os.path.join(args.base_dir, folder)
                        
                        result, score, _ = test(
                            model, 
                            data_type=f'{k}_S{s}', 
                            swap_model=k, 
                            root_dir=data_root
                        )
                        pd_results.append(result)
                        pd_scores.append(score)

            
        out_result = f'{args.out_dir}/xgboost_results.csv'
        df = pd.DataFrame(pd_results)
        grouped = (
            df.groupby('swap_model', as_index=False)[
                ['accuracy', 'precision', 'recall', 'f1_score', 'auc']
            ]
            .agg(['mean', 'std'])
            .round(4)
        )

        grouped.columns = ['swap_model'] + [
            f'{metric}_{stat}' for metric, stat in grouped.columns[1:]
        ]
        grouped.to_csv(out_result, index=False)

        # PD loss----------------------------------------------------------------
        test_subjects = [c for c in df.columns if c not in ('data', 'swap_model')]

        out_score = f'{args.out_dir}/xgboost_scores.csv'
        df = pd.DataFrame(pd_scores)
        df.to_csv(out_score, index=False)

        test_subjects = [c for c in df.columns if c not in ('data', 'swap_model')]
        real_ref = df[df['swap_model'] == 'real_test'][test_subjects].mean()

        df_swaps = df[~df['swap_model'].isin(['real_test'])].copy()

        subject_diffs = (df_swaps[test_subjects] - real_ref).abs()

        df_swaps['seed_pd_loss'] = subject_diffs.mean(axis=1)

        result = (
            df_swaps.groupby('swap_model')['seed_pd_loss']
            .agg(pd_loss_mean='mean', pd_loss_std='std')
            .round(4)
            .reset_index()
        )

        result.to_csv(f'{args.out_dir}/PD_loss.csv')

        subject_diffs['swap_model'] = df_swaps['swap_model'].values
        df_stat = subject_diffs.groupby('swap_model', as_index=False)[test_subjects].mean()
        df_stat.to_csv(f'{args.out_dir}/PD_loss_subjects.csv')

        # grouped = (
        #     df.groupby('swap_model', as_index=False)[
        #         test_subjects
        #     ]
        #     .agg(['mean', 'std'])
        #     .round(4)
        # )

        # grouped.columns = ['swap_model'] + [
        #     f'{metric}_{stat}' for metric, stat in grouped.columns[1:]
        # ]
        # grouped.to_csv(out_score, index=False)
        print('xgboost results saved!')

