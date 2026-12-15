"""Train on the existing five folds using the analysis15 AU feature definitions."""
import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from xgboost import XGBClassifier


def features(au):
    au = np.asarray(au, dtype=float)
    if au.shape != (100, 25) or not np.isfinite(au).all():
        raise ValueError(f"Expected a finite 100 x 25 AU array, got {au.shape}")
    return np.stack((au.mean(0), np.abs(au[3:] - au[:-3]).mean(0),
                     np.percentile(au, 95, axis=0) - np.percentile(au, 5, axis=0)))


def metrics(y, probability):
    predicted = probability >= 0.5
    return dict(acc=accuracy_score(y, predicted),
                prec=precision_score(y, predicted, zero_division=0),
                rec=recall_score(y, predicted, zero_division=0),
                f1=f1_score(y, predicted, zero_division=0),
                auc=roc_auc_score(y, probability) if len(np.unique(y)) > 1 else np.nan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip_dir", default="video_samples", help="Directory containing fold1 through fold5 and their real AU .npy files")
    parser.add_argument("--out_dir", default="output/xgb_folds")
    # parser.add_argument("--exclude", nargs="*", default=["HC-S26", "PD-S32"])
    parser.add_argument("--exclude", nargs="*", default=[])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--w_min", type=float, default=3)
    parser.add_argument("--w_max", type=float, default=12)
    args = parser.parse_args()
    if not 0 <= args.beta <= 1 or args.w_min > args.w_max:
        parser.error("beta must be between 0 and 1, and w_min must not exceed w_max")

    records, arrays = [], []
    seen_names, subject_folds = set(), {}
    for fold in range(1, 6):
        directory = Path(args.clip_dir) / f"fold{fold}"
        if not directory.is_dir():
            raise ValueError(f"Missing fold directory: {directory}")
        paths = sorted(path for path in directory.glob("*.npy") if not path.stem.endswith("_id"))
        for path in paths:
            match = re.match(r"((?:PD|HC)-S\d+)", path.stem)
            subject = match.group(1) if match else path.stem
            if not subject.startswith(("PD", "HC")):
                raise ValueError(f"Cannot determine PD/HC label for {path}")
            if subject in args.exclude:
                continue
            if path.stem in seen_names:
                raise ValueError(f"Duplicate clip name: {path.stem}")
            if subject in subject_folds and subject_folds[subject] != fold:
                raise ValueError(f"Subject {subject} appears in more than one fold")
            seen_names.add(path.stem)
            subject_folds[subject] = fold
            records.append(dict(name=path.stem, subject_id=subject,
                                label=int(subject.startswith("PD")), fold=fold))
            try:
                arrays.append(features(np.load(path, allow_pickle=False)))
            except ValueError as error:
                raise ValueError(f"{path}: {error}") from error
        if not any(record["fold"] == fold for record in records):
            raise ValueError(f"No usable AU clips in {directory}")

    data = pd.DataFrame(records)
    values = np.stack(arrays)
    families = {"lvl": [0], "vel": [1], "amp": [2], "combined": [0, 1, 2]}
    family_names = ("lvl", "vel", "amp")
    print(f"{len(data)} clips, {data.subject_id.nunique()} subjects in five existing folds")

    def scale(values):
        return (values - values.min()) / (values.max() - values.min() + 1e-8)

    for family, indices in families.items():
        out = Path(args.out_dir) if family == "combined" else Path(args.out_dir) / family
        out.mkdir(parents=True, exist_ok=True)
        matrix = values[:, indices, :].reshape(len(data), -1)
        names = [f"AU_{family_names[index]}_{au}" for index in indices for au in range(25)]
        rows, importances, subjects, fold_weights = [], [], [], {}
        for fold in range(1, 6):
            train = data.fold.to_numpy() != fold
            test = ~train
            labels = data.label.to_numpy()
            if len(np.unique(labels[train])) != 2:
                raise ValueError(f"Training data for fold {fold} must contain both classes")
            model = XGBClassifier(n_estimators=300, learning_rate=0.03, max_depth=3,
                                  min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
                                  random_state=args.seed, n_jobs=-1)
            model.fit(matrix[train], labels[train])
            booster = model.get_booster()
            gain_dict = booster.get_score(importance_type="gain")
            gain = np.array([gain_dict.get(f"f{i}", 0.0) for i in range(len(names))])
            shap = np.abs(booster.predict(xgb.DMatrix(matrix[train]), pred_contribs=True)[:, :-1]).mean(0)
            score = args.beta * scale(shap) + (1 - args.beta) * scale(gain)
            for name, gain_value, shap_value, score_value in zip(names, gain, shap, score):
                importances.append(dict(fold=fold, feature=name, gain=gain_value, shap=shap_value, score=score_value))
            for split, mask in (("train", train), ("test", test)):
                frame = data.loc[mask, ["subject_id", "label"]].copy()
                probability = model.predict_proba(matrix[mask])[:, 1]
                frame["p"] = probability
                subject = frame.groupby("subject_id").agg(label=("label", "first"), p=("p", "mean")).reset_index()
                rows.append(dict(fold=fold, split=split, level="clip", n=len(frame), **metrics(frame.label, probability)))
                rows.append(dict(fold=fold, split=split, level="subject", n=len(subject), **metrics(subject.label, subject.p)))
                if split == "test":
                    subjects.append(subject.assign(fold=fold))
            per_au = score.reshape(len(indices), 25).max(axis=0)
            weights = np.rint(args.w_min + (args.w_max - args.w_min) * scale(per_au)).astype(int)
            fold_weights[fold] = weights
            np.save(out / f"au_weights_fold{fold}.npy", weights)
            (out / f"au_weights_fold{fold}.txt").write_text(" ".join(map(str, weights)) + "\n")
            print(f"{family}: fold {fold} complete")

        result = pd.DataFrame(rows)
        result.to_csv(out / "metrics_per_fold.csv", index=False)
        result.groupby(["split", "level"])[["acc", "prec", "rec", "f1", "auc"]].agg(["mean", "std"]).round(3).to_csv(out / "metrics_mean.csv")
        pd.concat(subjects).to_csv(out / "test_subject_scores.csv", index=False)
        importance = pd.DataFrame(importances)
        summary = importance.groupby("feature").agg(gain=("gain", "mean"), shap=("shap", "mean"),
                                                     score=("score", "mean"), score_sd=("score", "std")).reset_index()
        summary["stable"] = summary.score / (1 + summary.score_sd / (summary.score + 1e-8))
        summary.sort_values("score", ascending=False).to_csv(out / "feature_importance.csv", index=False)
        summary["au"] = summary.feature.str.extract(r"_(\d+)$")[0].astype(int)
        per_au = summary.groupby("au").stable.max().reindex(range(25), fill_value=0).to_numpy()
        weights = np.rint(args.w_min + (args.w_max - args.w_min) * scale(per_au)).astype(int)
        np.save(out / "au_weights.npy", weights)
        (out / "au_weights.txt").write_text(" ".join(map(str, weights)) + "\n")
        pd.DataFrame(fold_weights).T.rename_axis("fold").to_csv(out / "au_weights_per_fold.csv")


if __name__ == "__main__":
    main()
