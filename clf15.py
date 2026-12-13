"""PD vs HC classification on Nasrin's features (lvl, vel gap3, amp; 25 OpenGraphAU AUs), leave-one-fold-out over the 5 CAMERA folds.
Protocols: real_trained = train on REAL clips of the other folds, test on real / pretrained / base / NeuroFaceSwap clips of the held-out fold.
           swap_trained = train on SWAPS (same model, same seed) of the other folds, test on that model's swaps of the held-out fold.
NeuroFaceSwap has 5 seeds: scores are averaged over seeds per clip before computing AUC/BA.
XGBoost = XGBoost_folds.py settings (5 model seeds averaged), BA threshold = training PD prevalence.
SVM = SVM_folds.py settings (linear+rbf grid, inner subject-grouped CV on training folds, class_weight balanced), BA threshold 0.
Summary = mean over the 5 folds of the per-fold AUC/BA; 95% CI = bootstrap of subjects within fold x diagnosis.
"""
import os, json, re, numpy as np, pandas as pd, warnings
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier
warnings.filterwarnings('ignore')
W = '/home/fatemeh/PD-face/PD_Face_Avatar/PD_preserved_deidentification/YT_ws'; 
N = W + '/step15_paper'
OUT = N + '/out'; LOC = N + '/local'
Z = np.load(LOC + '/feats.npz'); names = Z['names']; ff = Z['fold']; y = Z['y']; REAL = Z['real']
subjects = []
for name in names:
    subjects.append(str(name))
if len(set(subjects)) != len(subjects):
    raise ValueError('Multiple clips per subject: subject-grouped cross-validation and bootstrap are required')
if set(np.unique(y)) != {0, 1}:
    raise ValueError('Classification requires both PD and HC samples')
if np.any(ff != 1):
    raise ValueError('This analysis expects the original fold1 dataset only')
if min(np.bincount(y.astype(int), minlength=2)) < 5:
    raise ValueError('At least five subjects per class are required')
ff = np.zeros(len(y), dtype=int)
splitter = StratifiedKFold(5, shuffle=True, random_state=0)
for fold_number, (_, test_indices) in enumerate(splitter.split(np.zeros(len(y)), y), 1):
    ff[test_indices] = fold_number
os.makedirs(LOC, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
pd.DataFrame({'name': names, 'subject_id': subjects, 'label': y, 'fold': ff}).to_csv(LOC + '/clf_folds.csv', index=False)
MOD = {}
for k in Z.files:
    if '__' in k: m, v = k.split('__'); MOD.setdefault(m, {})[v] = Z[k]
FAMSETS = {'lvl': [0], 'vel': [1], 'amp': [2], 'combined': [0, 1, 2]}
X = lambda F, fs: F[:, fs, :].reshape(len(F), -1)
B = int(os.environ.get('NBOOT', 2000))
CLFS = os.environ.get('CLFS', 'xgb,svm').split(',')

def fit_predict(clf, Xtr, ytr, Xtes):
    if clf == 'xgb':
        ms = [XGBClassifier(n_estimators=300, learning_rate=0.03, max_depth=3, min_child_weight=5, subsample=0.8,
                            colsample_bytree=0.8, random_state=s, n_jobs=8).fit(Xtr, ytr) for s in range(5)]
        return [np.mean([m.predict_proba(Xt)[:, 1] for m in ms], 0) for Xt in Xtes], ytr.mean()
    grid = [{'svc__kernel': ['linear'], 'svc__C': [1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1]},
            {'svc__kernel': ['rbf'], 'svc__C': [0.1, 0.3, 1, 3, 10, 30], 'svc__gamma': ['scale', 1e-3, 3e-3, 1e-2]}]
    gs = GridSearchCV(make_pipeline(StandardScaler(), SVC(class_weight='balanced')), grid, scoring='roc_auc', n_jobs=16,
                      cv=StratifiedKFold(5, shuffle=True, random_state=0)).fit(Xtr, ytr)   # one clip per subject -> grouping = stratified
    return [gs.best_estimator_.decision_function(Xt) for Xt in Xtes], 0.0

def bal_acc(yt, s, thr):
    yh = s >= thr; return 0.5 * ((yh[yt == 1]).mean() + (~yh[yt == 0]).mean())

# scores[(clf, protocol, famset, condition)] = (score vector over all clips (OOF), threshold per clip)
SC = {}
for clf in CLFS:
    for fsn, fs in FAMSETS.items():
        for k in range(1, 6):
            tr, te = ff != k, ff == k
            # real-trained
            tests = {'real': X(REAL, fs)[te]}
            for m, seeds in MOD.items():
                for v, F in seeds.items(): tests[f'{m}__{v}'] = X(F, fs)[te]
            preds, thr = fit_predict(clf, X(REAL, fs)[tr], y[tr], list(tests.values()))
            for (c, _), p in zip(tests.items(), preds):
                key = (clf, 'real_trained', fsn, c); SC.setdefault(key, [np.full(len(y), np.nan), np.full(len(y), np.nan)])
                SC[key][0][te] = p; SC[key][1][te] = thr
            # swap-trained (same model + seed for train and test)
            for m, seeds in MOD.items():
                for v, F in seeds.items():
                    (p,), thr = fit_predict(clf, X(F, fs)[tr], y[tr], [X(F, fs)[te]])
                    key = (clf, 'swap_trained', fsn, f'{m}__{v}'); SC.setdefault(key, [np.full(len(y), np.nan), np.full(len(y), np.nan)])
                    SC[key][0][te] = p; SC[key][1][te] = thr
            print(clf, fsn, 'fold', k, flush=True)
# swap-trained 'real' = real-trained real
for clf in CLFS:
    for fsn in FAMSETS: SC[(clf, 'swap_trained', fsn, 'real')] = SC[(clf, 'real_trained', fsn, 'real')]
# average seeds -> condition score
COND = {}
for (clf, pr, fsn, c), (s, t) in SC.items():
    m = c.split('__')[0]; COND.setdefault((clf, pr, fsn, m), []).append((s, t))
COND = {k: (np.mean([a for a, _ in v], 0), v[0][1], len(v)) for k, v in COND.items()}
for (clf, pr, fsn, condition), (scores, thresholds) in SC.items():
    if '__' in condition:
        COND[(clf, pr, fsn, condition)] = (scores, thresholds, 1)
np.savez(LOC + '/clf_scores.npz', **{'|'.join(k): np.stack([v[0], v[1]]) for k, v in COND.items()})

def strata(seed):
    r = np.random.RandomState(seed); G = [np.where((ff == f) & (y == c))[0] for f in range(1, 6) for c in (0, 1)]
    return [np.concatenate([g[r.randint(len(g), size=len(g))] for g in G]) for _ in range(B)]
BS = strata(0)
def foldmean(s, t, idx=None):
    idx = np.arange(len(y)) if idx is None else idx; fa, fb, fA, fB = [], [], [], []
    for f in range(1, 6):
        i = idx[ff[idx] == f]; fa.append(roc_auc_score(y[i], s[i])); fb.append(bal_acc(y[i], s[i], t[i][0]))
    return np.mean(fa), np.mean(fb), fa, fb

rows, fold_rows = [], []
for (clf, pr, fsn, m), (s, t, ns) in COND.items():
    auc, ba, fa, fb = foldmean(s, t); bs = np.array([foldmean(s, t, b)[:2] for b in BS])
    rows.append(dict(clf=clf, protocol=pr, features=fsn, condition=m, n_seeds=ns, auc=auc, auc_lo=np.percentile(bs[:, 0], 2.5), auc_hi=np.percentile(bs[:, 0], 97.5),
                     ba=ba, ba_lo=np.percentile(bs[:, 1], 2.5), ba_hi=np.percentile(bs[:, 1], 97.5), pooled_auc=roc_auc_score(y, s)))
    for f in range(5): fold_rows.append(dict(clf=clf, protocol=pr, features=fsn, condition=m, fold=f + 1, auc=fa[f], ba=fb[f]))
pd.DataFrame(rows).to_csv(OUT + '/clf_summary.csv', index=False); pd.DataFrame(fold_rows).to_csv(OUT + '/clf_per_fold.csv', index=False)

# paired differences (same bootstrap draws for both conditions)
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); c = 0
    for r, i in enumerate(o): c = max(c, min(1, p[i] * (len(p) - r))); adj[i] = c
    return adj
rows = []
for clf in CLFS:
    for pr in ('real_trained', 'swap_trained'):
        for fsn in FAMSETS:
            for a, b in (('base', 'real'), ('nfs', 'real'), ('nfs', 'base'), ('pretrained', 'real')):
                if (clf, pr, fsn, a) not in COND or (clf, pr, fsn, b) not in COND:
                    continue
                A, Bc = COND[(clf, pr, fsn, a)], COND[(clf, pr, fsn, b)]
                for met, j in (('AUC', 0), ('BA', 1)):
                    d = foldmean(*A[:2])[j] - foldmean(*Bc[:2])[j]
                    bd = np.array([foldmean(*A[:2], bb)[j] - foldmean(*Bc[:2], bb)[j] for bb in BS])
                    p = min(1, 2 * min((bd <= 0).mean(), (bd >= 0).mean()))
                    rows.append(dict(clf=clf, protocol=pr, features=fsn, metric=met, comparison=f'{a} - {b}', diff=d,
                                     ci_lo=np.percentile(bd, 2.5), ci_hi=np.percentile(bd, 97.5), p_boot=p))
T = pd.DataFrame(rows); T['p_holm'] = np.nan
for _, g in T.groupby(['clf', 'protocol', 'metric']): T.loc[g.index, 'p_holm'] = holm(g.p_boot.values)
T.to_csv(OUT + '/clf_paired.csv', index=False)
print('clf done')
