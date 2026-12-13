"""Paper analysis: real vs SimSwap (base) vs NeuroFaceSwap (f1), target = ronaldo.jpg, CAMERA, 5 folds.
Features (Nasrin's definition, per clip = 100 consecutive frames @60 fps, per AU, OpenGraphAU 25 AUs, no smoothing):
  lvl = mean intensity, vel = mean |a(t+3)-a(t)| (frame gap 3), amp = P95 - P5.
Outputs: out/*.csv (aggregates only, no subject ids) + out/summary.json; per-clip tables stay in local/ (never shared).
"""
import os, glob, json, re, numpy as np, pandas as pd, warnings
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score
warnings.filterwarnings('ignore')
W = '/home/fatemeh/PD-face/PD_Face_Avatar/PD_preserved_deidentification/YT_ws'; 
N = W + '/step15_paper'; P14 = W + '/step14_ronaldo/pred'; S = W + '/step12'
OUT = N + '/out'; LOC = N + '/local'; os.makedirs(OUT, exist_ok=True); os.makedirs(LOC, exist_ok=True)
B = int(os.environ.get('NBOOT', 5000)); rs = np.random.RandomState(0)
AU = (1, 2, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 23, 24, 25, 26, 27, 32)
UPPER = [i for i, a in enumerate(AU) if a in (1, 2, 4, 5, 6, 7)]; LOWER = [i for i in range(25) if i not in UPPER]
FAMS = ('lvl', 'vel', 'amp'); GAP = 3

# ---------------- clips, folds, labels
fold = {os.path.basename(p)[:-4]: f for f in range(1, 6) for p in glob.glob(f'{W}/video_samples/fold{f}/*.mp4')}
names = sorted(fold); ff = np.array([fold[n] for n in names]); y = np.array([n.startswith('PD') for n in names]).astype(int)
WSEL = {f: np.load(f'./output/xgb_folds/au_weights_fold{f}.npy')[:25] for f in range(1, 6)}
SEL = {f: [i for i in range(25) if WSEL[f][i] >= 10] for f in range(1, 6)}   # stat_tests.py rule

def feats(a):
    a = np.asarray(a, float)
    return np.stack([a.mean(0), np.abs(a[GAP:] - a[:-GAP]).mean(0), np.percentile(a, 95, 0) - np.percentile(a, 5, 0)])  # 3x25

REF = {n: np.load(f'{S}/cache/{n}.npz') for n in names}
REAL_AU = {n: REF[n]['au'] for n in names}
nrm = lambda x: x / np.linalg.norm(x)

def pred_path(v, n):
    for root in (N + '/pred', P14):
        p = f'{root}/{v}/{n}.npz'
        if os.path.exists(p): return p

def load(v, sub=None):
    sub = names if sub is None else sub; o = {}
    for n in sub:
        p = pred_path(v, n)
        if p: o[n] = np.load(p)
    return o

def corr(a, b):
    a = a - a.mean(0); b = b - b.mean(0); d = np.sqrt((a**2).sum(0) * (b**2).sum(0))
    return np.where(d > 1e-6, (a*b).sum(0) / np.maximum(d, 1e-9), np.nan)

def clipmetrics(n, z):
    r = REF[n]; d = np.abs(z['au'] - r['au']); sl = np.where(d < .05, .5*d*d/.05, d - .025)
    return dict(ts=np.nanmean(corr(r['au'], z['au'])), pAU=100*sl.mean(), nerr=float((np.abs(feats(z['au']) - FR[n]) / SDR).mean()),
                arc=float(nrm(z['arc']) @ nrm(r['arc'][50:].mean(0))), w6=float(nrm(z['w6']) @ nrm(r['w6'][12:].mean(0))))

MODELS = {'base': [f'base_m{s}' for s in range(1,6)], 'nfs': [f'nfs_m{s}' for s in range(1, 6)]}
ABL = {}
# MODELS = {'pretrained': ['pretrained'], 'base': ['base200'], 'nfs': [f'f1_s{s}' for s in range(1, 6)]}
# ABL = {'R0_base600': [f'R0_base_s{s}' for s in (1, 2, 3)], 'nfs600_f1': [f'f1_s{s}' for s in (1, 2, 3)]}
F_real = np.stack([feats(REAL_AU[n]) for n in names])                      # n x 3 x 25
FR = dict(zip(names, F_real)); SDR = F_real.std(0) + 1e-6                    # between-subject SD of each real feature
FE, MET, SEEDF = {}, {}, {}
for m, vs in {**MODELS, **ABL}.items():
    sub = names if m in MODELS else [n for n in names if fold[n] == 1]
    per = []
    for v in vs:
        z = load(v, sub)
        if len(z) < len(sub): print('INCOMPLETE', m, v, len(z), len(sub)); continue
        per.append((v, z))
    SEEDF[m] = {v: np.stack([feats(z[n]['au']) for n in sub]) for v, z in per}
    MET[m] = pd.DataFrame([{**clipmetrics(n, z[n]), 'seed': v, 'name': n} for v, z in per for n in sub])
    print(m, 'seeds used:', [v for v, _ in per])
# real self-similarity reference for identity (first vs last frames of the same real clip)
real_id = pd.DataFrame([dict(name=n, arc=float(nrm(REF[n]['arc'][:50].mean(0)) @ nrm(REF[n]['arc'][50:].mean(0))),
                             w6=float(nrm(REF[n]['w6'][:12].mean(0)) @ nrm(REF[n]['w6'][12:].mean(0)))) for n in names])

# ---------------- per-clip absolute feature error (raw intensity units), seed-averaged per clip
def err(m, sub_idx):
    """returns n x 3 x 25 abs error, averaged over seeds"""
    return np.mean([np.abs(Fm - F_real[sub_idx]) for Fm in SEEDF[m].values()], 0)
ALL = np.arange(len(names)); F1 = np.where(ff == 1)[0]
E = {m: err(m, ALL) for m in MODELS}; EA = {m: err(m, F1) for m in ABL}

def group_mean(Em, idx, g):
    if g == 'All': return Em[:, :, :].mean(2)
    if g == 'Upper': return Em[:, :, UPPER].mean(2)
    if g == 'Lower': return Em[:, :, LOWER].mean(2)
    return np.stack([Em[i][:, SEL[ff[k]]].mean(-1) for i, k in enumerate(idx)])   # Selected, fold specific

# ---------------- bootstrap helpers: resample subjects within fold x diagnosis strata
def strata_idx(idx):
    keys = list(zip(ff[idx], y[idx])); groups = {}
    for i, k in enumerate(keys): groups.setdefault(k, []).append(i)
    return [np.array(g) for g in groups.values()]
def boot_samples(idx, nb=B, seed=0):
    r = np.random.RandomState(seed); G = strata_idx(idx)
    return [np.concatenate([g[r.randint(len(g), size=len(g))] for g in G]) for _ in range(nb)]
BS_ALL = boot_samples(ALL); BS_F1 = boot_samples(F1, seed=1)

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); c = 0
    for r, i in enumerate(o): c = max(c, min(1, p[i] * (len(p) - r))); adj[i] = c
    return adj

def paired(d, bs):
    d = np.asarray(d, float); m = np.array([d[b].mean() for b in bs])
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5), wilcoxon(d).pvalue if np.any(d != 0) else 1.0

# ---- Table: AU feature error, NeuroFaceSwap - Base and NeuroFaceSwap - pretrained (Nasrin's format)
rows = []
for comp in (('nfs', 'base'),): #, ('nfs', 'pretrained'), ('base', 'pretrained')
    for fi, fam in enumerate(FAMS):
        for g in ('All', 'Selected', 'Upper', 'Lower'):
            a = group_mean(E[comp[0]], ALL, g)[:, fi]; b = group_mean(E[comp[1]], ALL, g)[:, fi]
            d, lo, hi, p = paired(a - b, BS_ALL)
            rows.append(dict(outcome='AU absolute error', feature=fam, au_group=g, comparison=f'{comp[0]} - {comp[1]}',
                             mean_a=a.mean(), mean_b=b.mean(), diff=d, ci_lo=lo, ci_hi=hi, p=p))
T_err = pd.DataFrame(rows)
T_err['p_holm'] = np.nan
for c, g in T_err.groupby('comparison'): T_err.loc[g.index, 'p_holm'] = holm(g.p.values)
T_err.to_csv(OUT + '/table_au_error_stats.csv', index=False)

# ---- per-AU error with CI (for the per-AU dot plot)
rows = []
for m in MODELS:
    for fi, fam in enumerate(FAMS):
        for j in range(25):
            v = E[m][:, fi, j]; bm = np.array([v[b].mean() for b in BS_ALL[:2000]])
            rows.append(dict(model=m, feature=fam, au=f'AU{AU[j]}', au_idx=j, mean=v.mean(), lo=np.percentile(bm, 2.5), hi=np.percentile(bm, 97.5),
                             real_sd=F_real[:, fi, j].std(), selected_folds=sum(j in SEL[f] for f in range(1, 6))))
pd.DataFrame(rows).to_csv(OUT + '/per_au_error.csv', index=False)
rows = []
for fi, fam in enumerate(FAMS):
    for j in range(25):
        d, lo, hi, p = paired(E['nfs'][:, fi, j] - E['base'][:, fi, j], BS_ALL[:2000])
        rows.append(dict(feature=fam, au=f'AU{AU[j]}', diff=d, ci_lo=lo, ci_hi=hi, p=p))
T = pd.DataFrame(rows); T['p_holm'] = holm(T.p.values); T.to_csv(OUT + '/per_au_diff_nfs_base.csv', index=False)

# ---- group-level error means with CI per model (figure 4 group panel)
rows = []
for m in MODELS:
    for fi, fam in enumerate(FAMS):
        for g in ('All', 'Selected', 'Upper', 'Lower'):
            v = group_mean(E[m], ALL, g)[:, fi]; bm = np.array([v[b].mean() for b in BS_ALL])
            rows.append(dict(model=m, feature=fam, au_group=g, mean=v.mean(), lo=np.percentile(bm, 2.5), hi=np.percentile(bm, 97.5),
                             seed_sd=np.std([np.abs(Fs - F_real)[:, fi].mean() for Fs in SEEDF[m].values()], ddof=1) if len(SEEDF[m]) > 1 else np.nan))
pd.DataFrame(rows).to_csv(OUT + '/group_error.csv', index=False)

# ---- motion / identity metrics: model means, bootstrap CI, seed SD, paired tests
def seedavg(m):
    return MET[m].groupby('name')[['ts', 'pAU', 'nerr', 'arc', 'w6']].mean().loc[[n for n in names if n in set(MET[m].name)]]
rows = []; SA = {m: seedavg(m) for m in MODELS}
for m in MODELS:
    for k in ('ts', 'pAU', 'nerr', 'arc', 'w6'):
        v = SA[m][k].values; bm = np.array([v[b].mean() for b in BS_ALL])
        sd = MET[m].groupby('seed')[k].mean().std(ddof=1) if MET[m].seed.nunique() > 1 else np.nan
        rows.append(dict(model=m, metric=k, mean=v.mean(), lo=np.percentile(bm, 2.5), hi=np.percentile(bm, 97.5), seed_sd=sd))
for k in ('arc', 'w6'):
    v = real_id[k].values; bm = np.array([v[b].mean() for b in BS_ALL])
    rows.append(dict(model='real_self', metric=k, mean=v.mean(), lo=np.percentile(bm, 2.5), hi=np.percentile(bm, 97.5), seed_sd=np.nan))
pd.DataFrame(rows).to_csv(OUT + '/metric_means.csv', index=False)
pd.concat([MET[m].groupby('seed')[['ts', 'pAU', 'nerr', 'arc', 'w6']].mean().assign(model=m) for m in MODELS]).to_csv(OUT + '/seed_means.csv')
rows = []
for a, b in (('nfs', 'base'), ):#('nfs', 'pretrained'), ('base', 'pretrained')
    for k in ('ts', 'pAU', 'nerr', 'arc', 'w6'):
        d, lo, hi, p = paired(SA[a][k].values - SA[b][k].values, BS_ALL)
        rows.append(dict(comparison=f'{a} - {b}', metric=k, diff=d, ci_lo=lo, ci_hi=hi, p=p))
T = pd.DataFrame(rows); T['p_holm'] = np.nan
for c, g in T.groupby('comparison'): T.loc[g.index, 'p_holm'] = holm(g.p.values)
T.to_csv(OUT + '/metric_paired.csv', index=False)
# per fold
rows = []
for m in MODELS:
    for f in range(1, 6):
        s = SA[m].loc[[n for n in names if fold[n] == f]]
        e = {fam: E[m][ff == f, fi].mean() for fi, fam in enumerate(FAMS)}
        rows.append(dict(model=m, fold=f, **s.mean().to_dict(), **{f'err_{k}': v for k, v in e.items()}))
pd.DataFrame(rows).to_csv(OUT + '/per_fold_metrics.csv', index=False)

# ---- ablation (fold 1, 600 steps, 3 seeds each): AU loss on/off at equal training length
rows = []
SAA = {m: MET[m].groupby('name')[['ts', 'pAU', 'nerr', 'arc', 'w6']].mean().loc[[names[i] for i in F1]] for m in ABL}
for m in ABL:
    r = dict(model=m, seeds=len(SEEDF[m]))
    for k in ('ts', 'pAU', 'nerr', 'arc', 'w6'):
        r[k] = SAA[m][k].mean(); r[k + '_sd'] = MET[m].groupby('seed')[k].mean().std(ddof=1)
    for fi, fam in enumerate(FAMS):
        r['err_' + fam] = EA[m][:, fi].mean(); r['err_' + fam + '_sd'] = np.std([np.abs(Fs - F_real[F1])[:, fi].mean() for Fs in SEEDF[m].values()], ddof=1)
    rows.append(r)
pd.DataFrame(rows).to_csv(OUT + '/ablation_fold1.csv', index=False)
rows = []
# for k in ('ts', 'pAU', 'nerr', 'arc', 'w6'):
#     d, lo, hi, p = paired(SAA['nfs600_f1'][k].values - SAA['R0_base600'][k].values, BS_F1); rows.append(dict(metric=k, diff=d, ci_lo=lo, ci_hi=hi, p=p))
# for fi, fam in enumerate(FAMS):
#     d, lo, hi, p = paired(EA['nfs600_f1'][:, fi].mean(1) - EA['R0_base600'][:, fi].mean(1), BS_F1); rows.append(dict(metric='err_' + fam, diff=d, ci_lo=lo, ci_hi=hi, p=p))
# T = pd.DataFrame(rows); T['p_holm'] = holm(T.p.values); T.to_csv(OUT + '/ablation_paired.csv', index=False)

# ---------------- dataset table (aggregates only)
# nm = pd.read_csv(W + '/name_map.csv'); demo = pd.read_csv('/mnt/TeamShare-camera/Booth_Processed/docs/demography_cleaned.csv')
# nm = nm[nm.name.isin(names)].copy(); nm['camera_id'] = nm.camera_id.astype(int)
# demo = demo.drop_duplicates('ID').set_index('ID')
# nm['age'] = nm.camera_id.map(demo['age']); nm['ysd'] = nm.camera_id.map(demo['years_since_diagnosis']); nm['fold'] = nm.name.map(fold)
# rows = []
# for f in list(range(1, 6)) + ['All']:
#     d = nm if f == 'All' else nm[nm.fold == f]
#     for g in ('PD', 'HC'):
#         s = d[d.label == g]; a = pd.to_numeric(s.age, errors='coerce'); t = pd.to_numeric(s.ysd, errors='coerce')
#         rows.append(dict(test_fold=f, group=g, participants=s.subject_id.nunique(), videos=len(s), frames_per_video=100,
#                          female=int((s.sex == 'F').sum()), age_mean=a.mean(), age_sd=a.std(), age_n=int(a.notna().sum()),
#                          years_since_dx_mean=t.mean() if g == 'PD' else np.nan, years_since_dx_sd=t.std() if g == 'PD' else np.nan, ysd_n=int(t.notna().sum())))
# pd.DataFrame(rows).to_csv(OUT + '/table_dataset.csv', index=False)

# ---------------- save per-clip local data for the classifier and figures (LOCAL ONLY)
np.savez(LOC + '/feats.npz', names=np.array(names), fold=ff, y=y, real=F_real,
         **{f'{m}__{v}': a for m in MODELS for v, a in SEEDF[m].items()})
json.dump(dict(SEL={f: [f'AU{AU[i]}' for i in SEL[f]] for f in SEL}, UPPER=[f'AU{AU[i]}' for i in UPPER],
               seeds={m: list(SEEDF[m]) for m in SEEDF}, n=len(names), nboot=B), open(OUT + '/meta.json', 'w'), indent=1)
print('analysis done')
