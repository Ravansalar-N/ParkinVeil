"""Build the fixed clip cache (replaces the random 'video_samples' fill). Run ONCE, reuse in every later run.
For every TEST subject of each fold, take ALL its videos and cut ONE block of K consecutive frames per video.
  python make_clips.py --root_video <root> --folds folds.csv --k 150 --out_root video_samples
Output  <out_root>/fold{f}/<video>.mp4        clip (frames start..start+K-1, re-encoded)
        <out_root>/fold{f}/<video>.npy        REAL AU rows for the same frames (sliced from the existing full-video npy)
        <out_root>/fold{f}/<video>.json       start, n, source frame count, npy length
        <out_root>/manifest.csv
Videos may be in <root> or <root>/<subject_dir>; AU files are in <root>/<video>.npy.
Selection is made from the REAL AU only, so swap/base/fine-tune all see identical frames."""
import argparse, os, re, json
import numpy as np, pandas as pd, cv2
from scipy.ndimage import uniform_filter1d

NAME_RE = re.compile(r'((?:PD|HC)-S\d+)-(E\d+)')


def pick_start(au, k, mode, smooth=3):
    T = len(au)
    if T <= k:
        return 0
    if mode == 'mid':
        return (T - k) // 2
    a = uniform_filter1d(np.asarray(au, float), smooth, axis=0, mode='nearest')
    m = np.abs(np.diff(a, axis=0)).mean(1)              # per-frame motion
    c = np.concatenate([[0], np.cumsum(m)])
    s = c[k - 1:] - c[:len(c) - k + 1]                  # sum over k-1 diffs per start
    return int(np.argmax(s[:T - k + 1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root_video', required=True)
    ap.add_argument('--folds', required=True)           # csv: subject_id (or subject), fold
    ap.add_argument('--sub_col', default='subject_id')
    ap.add_argument('--k', type=int, default=120)
    ap.add_argument('--select', choices=['motion', 'mid'], default='motion')
    ap.add_argument('--out_root', default='video_samples')
    a = ap.parse_args()

    fo = pd.read_csv(a.folds)
    sub2fold = dict(zip(fo[a.sub_col], fo['fold']))
    rows = []
    skipped = []
    video_dirs = [a.root_video] + [
        os.path.join(a.root_video, entry)
        for entry in sorted(os.listdir(a.root_video))
        if os.path.isdir(os.path.join(a.root_video, entry))
        and os.path.abspath(os.path.join(a.root_video, entry)) != os.path.abspath(a.out_root)
    ]
    for sp in video_dirs:
        for v in sorted(f for f in os.listdir(sp) if f.lower().endswith('.mp4')):
            name = os.path.splitext(v)[0]
            m = NAME_RE.search(name)
            sid = name if name in sub2fold else (m.group(1) if m else None)
            if sid not in sub2fold:
                print('no fold for', name); continue
            fold = int(sub2fold[sid])
            od = os.path.join(a.out_root, f'fold{fold}'); os.makedirs(od, exist_ok=True)
            out_mp4 = os.path.join(od, name + '.mp4')
            if os.path.exists(out_mp4.replace('.mp4', '.json')):
                continue                                  # already cached: never change it
            npy_p = os.path.join(a.root_video, name + '.npy')
            if not os.path.exists(npy_p):
                print('no npy', name); continue
            au = np.load(npy_p)
            cap = cv2.VideoCapture(os.path.join(sp, v))
            nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS)
            if nfr != len(au):                            # misaligned AU/video: exclude
                skipped.append(dict(name=name, subject_id=sid, fold=fold, T=min(nfr, len(au)), reason='misaligned'))
                continue
            T = min(nfr, len(au))
            if T < a.k:                                   # too short: never enters swap
                skipped.append(dict(name=name, subject_id=sid, fold=fold, T=T))
                continue
            s = pick_start(au[:T], a.k, a.select)
            n = min(a.k, T - s)
            cap.set(cv2.CAP_PROP_POS_FRAMES, s)
            ok, fr = cap.read()
            if not ok:
                print('read fail', name); continue
            h, w = fr.shape[:2]
            wr = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
            wr.write(fr); got = 1
            while got < n:
                ok, fr = cap.read()
                if not ok:
                    break
                wr.write(fr); got += 1
            wr.release(); cap.release()
            np.save(out_mp4.replace('.mp4', '.npy'), au[s:s + got])
            info = dict(name=name, subject_id=sid, fold=fold, start=s, n=got, video_frames=nfr,
                        npy_len=len(au), fps=fps, select=a.select, k=a.k)
            json.dump(info, open(out_mp4.replace('.mp4', '.json'), 'w'))
            rows.append(info)
    if skipped:
        sk = pd.DataFrame(skipped)
        sk.to_csv(os.path.join(a.out_root, 'skipped_short.csv'), index=False)
        print('skipped (<k frames):', len(sk)); print(sk.groupby('fold').size())
    if rows:
        mp = os.path.join(a.out_root, 'manifest.csv')
        df = pd.DataFrame(rows)
        if os.path.exists(mp):
            df = pd.concat([pd.read_csv(mp), df]).drop_duplicates('name')
        df.to_csv(mp, index=False)
        print(df.groupby('fold').agg(videos=('name', 'size'), subjects=('subject_id', 'nunique'), n_min=('n', 'min')))
        print('nfr != npy_len:', int((df.video_frames != df.npy_len).sum()))


if __name__ == '__main__':
    main()
