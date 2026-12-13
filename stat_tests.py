import os
import json
import numpy as np
import pandas as pd
from scipy import stats
import argparse
from scipy.signal import find_peaks

def build_parser():
    parser = argparse.ArgumentParser(description="Statistical Analysis Runner with Clinical Equivalence & TOST")
    # ----- models -----
    parser.add_argument('--real_data_path', type=str, default="./video_samples", help='path to the real video data')
    parser.add_argument("--models", type=json.loads, help='map to models: folder_name: model_key')
    parser.add_argument("--non_base_models", nargs="+", help='list of non base models keys')
    parser.add_argument("--base_model", type=str, help='base model key')
    parser.add_argument("--weight_map", type=json.loads, help='map models to weights: model_key: weight_name')

    # --- paths ---
    parser.add_argument("--out_path", default="output/weights_exp/statistical_results.txt")
    parser.add_argument("--base_dir", default="output/test_samples",
                        help='dir to test samples root folder')
    parser.add_argument("--weight_dir", default="output/xgboost")
    parser.add_argument("--pd_loss_path", default="", help='path to pd_loss_subjects.csv')

    # --- scalars ---
    parser.add_argument("--numAU", type=int, default=25)
    parser.add_argument("--num_seed", type=int, default=5)
    

    parser.add_argument("--weights", nargs="+",
                        default=["w0", "w1"], metavar="METRIC")

    # --- Clinical & Equivalence Testing Parameters ---
    parser.add_argument("--id_threshold", type=float, default=0.35,
                        help="Face verification de-identification threshold (e.g. 0.35 for ArcFace cosine distance)")
    parser.add_argument("--default_delta", type=float, default=0.05,
                        help="Default equivalence margin for TOST (delta)")
    parser.add_argument("--delta_map", type=json.loads, default='{"corr": 0.05, "agr": 0.03, "pau": 0.03, "PD_MAE": 0.05}',
                        help="Per-metric clinical equivalence bounds")

    return parser


class StatisticalTest:
    def __init__(self, args):
        self.args = args
        self.models = args.models
        self.weights = args.weights
        self.videos = [f for f in os.listdir(args.real_data_path) if f.lower().endswith((".mp4"))]
        self.numAU = args.numAU
        self.id_threshold = args.id_threshold
        self.delta_map = args.delta_map

        # Extract PD indices for each weight, limited to numAU
        self.pd_aus = {w: [] for w in self.weights}
        for n in self.weights:
            w_file = os.path.join(args.weight_dir, f'au_weights_{n}.npy')
            if os.path.exists(w_file):
                w_arr = np.load(w_file)
                self.pd_aus[n] = [idx for idx, val in enumerate(w_arr) if (10 <= val and idx < self.numAU)]
                # print(w_arr, self.pd_aus)
            else:
                self.pd_aus[n] = []

        self.og_aus = [
            "AU1", "AU2", "AU4", "AU5", "AU6", 
            "AU7", "AU9", "AU10", "AU11", "AU12", 
            "AU13", "AU14", "AU15", "AU16", "AU17", 
            "AU18", "AU19", "AU20", "AU22", "AU23", 
            "AU24", "AU25", "AU26", "AU27", "AU28"
        ]

        self.data = self.collect_experiment_data(args.base_dir, self.models, num_seed=args.num_seed)

    # ========================== DATA COLLECTION ==========================

    def collect_experiment_data(self, base_dir, models, num_seed=5):

        data = {k: {m: {v: [] for v in self.videos} for m in [*models.values(), 'real']} for k in ['of', 'og']}

        all_folders = os.listdir(base_dir)

        for s in range(1, num_seed + 1):
            for m, key in models.items():
                prefix = f"{m}{s}".lower()
                for folder in all_folders:
                    if folder.lower().startswith(prefix):
                        for video in self.videos:
                            video_name = os.path.splitext(video)[0]
                            og_au_path = os.path.join(base_dir, folder, f'{video_name}.npy')
                            og_au = np.load(og_au_path)
                            data['og'][key][video].append(og_au)

                            of_au_path =  os.path.join(base_dir, folder, f'{video_name}.csv')
                            df = pd.read_csv(of_au_path)
                            au_r_columns = [col for col in df.columns if col.endswith("_r")]
                            of_au = df[au_r_columns].to_numpy(dtype=np.float32)
                            data['of'][key][video].append(of_au)

        for video in self.videos:
            video_name = os.path.splitext(video)[0]
            og_au_path = os.path.join(self.args.real_data_path, f'{video_name}.npy')
            og_au = np.load(og_au_path)
            data['og']['real'][video].append(og_au)

            of_au_path =  os.path.join(self.args.real_data_path, f'{video_name}.csv')
            df = pd.read_csv(of_au_path)
            au_r_columns = [col for col in df.columns if col.endswith("_r")]
            of_au = df[au_r_columns].to_numpy(dtype=np.float32)
            data['of']['real'][video].append(of_au)
        return data

   # ========================== CLINICAL & STATISTICAL METRICS ==========================
    @staticmethod
    def compute_pearson_corr(x, y):
        """Calculate frame-wise Pearson correlation along the time axis for each AU"""
        # Input shape: (T, num_aus)
        vx = x - np.mean(x, axis=0, keepdims=True)
        vy = y - np.mean(y, axis=0, keepdims=True)
        std_x = np.std(x, axis=0)
        std_y = np.std(y, axis=0)
        
        denom = std_x * std_y
        # Handle an AU that is constant across frames and has zero standard deviation:
        valid_mask = denom > 1e-7
        corr = np.zeros(x.shape[1], dtype=np.float32)
        if np.any(valid_mask):
            cov = np.mean(vx[:, valid_mask] * vy[:, valid_mask], axis=0)
            corr[valid_mask] = cov / denom[valid_mask]
        return corr
    
    @staticmethod
    def compute_ccc(x, y):
        """
        Computes Lin's Concordance Correlation Coefficient (CCC).
        Inputs: (T, num_aus) or (T,)
        Returns: Array of shape (num_aus,) or scalar
        """
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        is_1d = (x.ndim == 1)
        if is_1d:
            x = x[:, None]
            y = y[:, None]

        mean_x = np.mean(x, axis=0)
        mean_y = np.mean(y, axis=0)
        var_x = np.var(x, axis=0)
        var_y = np.var(y, axis=0)
        cov_xy = np.mean((x - mean_x) * (y - mean_y), axis=0)

        denom = var_x + var_y + (mean_x - mean_y) ** 2
        valid = denom > 1e-7
        ccc = np.zeros(x.shape[1], dtype=np.float64)
        ccc[valid] = (2.0 * cov_xy[valid]) / denom[valid]

        return ccc[0] if is_1d else ccc

    @staticmethod
    def compute_directional_agreement(d_pred, d_real, eps=1e-4):
        """
        Computes frame-to-frame directional/sign agreement ratio.
        Inputs: Consecutive differences d = np.diff(seq, axis=0)
        Returns: Agreement ratio between 0 and 1
        """
        sign_p = np.where(d_pred > eps, 1, np.where(d_pred < -eps, -1, 0))
        sign_r = np.where(d_real > eps, 1, np.where(d_real < -eps, -1, 0))
        return np.mean(sign_p == sign_r, axis=0)

    @staticmethod
    def compute_blink_metrics(au45_seq, fps=30.0, height_thresh=0.5, distance_frames=5):
        """
        Extracts clinical blink features from AU45 time-series:
        1. Blink Rate per Minute
        2. Mean Blink Duration (seconds)
        """
        seq = np.asarray(au45_seq, dtype=np.float64).squeeze()
        peaks, properties = find_peaks(
            seq,
            height=height_thresh,
            distance=distance_frames,
            width=1,
            rel_height=0.5
        )
        n_blinks = len(peaks)
        duration_minutes = max(len(seq) / (fps * 60.0), 1e-5)
        blink_rate = n_blinks / duration_minutes
        widths = properties.get('widths', np.zeros(0))
        mean_duration = (np.mean(widths) / fps) if len(widths) > 0 else 0.0

        return blink_rate, mean_duration

    @staticmethod
    def run_tost(vec1, vec2, delta=0.05):
        """
        Two One-Sided Tests (TOST) for equivalence testing:
        H0: |mu1 - mu2| >= delta  (Non-equivalent)
        H1: -delta < mu1 - mu2 < delta (Clinically Equivalent)
        Returns: tost_p_value (max of p1, p2), mean_diff, 90% CI
        """
        diff = vec2 - vec1
        n = len(diff)
        mean_diff = np.mean(diff)
        sem_diff = stats.sem(diff)
        df = n - 1

        if sem_diff < 1e-12:
            is_equiv = abs(mean_diff) < delta
            return (0.0 if is_equiv else 1.0), mean_diff, (mean_diff, mean_diff)

        # Upper bound test: H01: mu_diff >= delta  vs  H11: mu_diff < delta
        t_upper = (delta - mean_diff) / sem_diff
        p_upper = 1.0 - stats.t.cdf(t_upper, df=df)

        # Lower bound test: H02: mu_diff <= -delta  vs  H12: mu_diff > -delta
        t_lower = (mean_diff - (-delta)) / sem_diff
        p_lower = 1.0 - stats.t.cdf(t_lower, df=df)

        # TOST p-value is the maximum of the two one-sided p-values
        p_tost = max(p_upper, p_lower)

        # 90% Confidence Interval (corresponds to two one-sided alpha=0.05 tests)
        ci_90 = stats.t.interval(0.90, df=df, loc=mean_diff, scale=sem_diff)
        return float(p_tost), float(mean_diff), ci_90

    @staticmethod
    def run_bland_altman(vec1, vec2):
        """
        Bland-Altman agreement analysis:
        Returns: bias (mean diff), std_diff, lower_LoA, upper_LoA (95% Limits of Agreement)
        """
        diff = vec2 - vec1
        bias = np.mean(diff)
        sd = np.std(diff, ddof=1)
        loa_lower = bias - 1.96 * sd
        loa_upper = bias + 1.96 * sd
        return float(bias), float(sd), float(loa_lower), float(loa_upper)

    @staticmethod
    def test_identity_deid(id_vec, threshold=0.35):
        """
        H1 Test for De-identification:
        Tests whether the cosine distance is significantly greater than the recognition threshold.
        One-sided t-test and Wilcoxon.
        """
        diff = id_vec - threshold
        t_stat, p_val_t = stats.ttest_1samp(id_vec, popmean=threshold, alternative='greater')
        try:
            w_stat, p_val_w = stats.wilcoxon(diff, alternative='greater')
        except ValueError:
            w_stat, p_val_w = 0.0, 1.0
        pct_above = np.mean(id_vec >= threshold) * 100.0
        return float(p_val_w), float(pct_above), np.mean(id_vec), stats.sem(id_vec)


    @staticmethod
    def _compute_paired_power(dz, n, alpha=0.05):
        if abs(dz) < 1e-9 or n <= 1:
            return alpha
        df = n - 1
        tcrit = stats.t.ppf(1 - alpha / 2, df=df)
        ncp = abs(dz) * np.sqrt(n)
        power = (1.0 - stats.nct.cdf(tcrit, df=df, nc=ncp)) + stats.nct.cdf(-tcrit, df=df, nc=ncp)
        return float(np.clip(power, 0.0, 1.0))

    @staticmethod
    def _run_wilcoxon(vec1, vec2):
        diff = vec2 - vec1
        n = len(diff)
        if np.allclose(diff, 0):
            return 0.0, 1.0, 0.0, 0.0, 0.0, 0.0

        stat, p_val = stats.wilcoxon(vec1, vec2, alternative="two-sided")
        mean_diff = np.mean(diff)
        sem_diff = stats.sem(diff)

        sd_diff = np.std(diff, ddof=1)
        dz = mean_diff / (sd_diff + 1e-12)
        effect_r = abs(dz) / np.sqrt(dz**2 + 4)
        power = StatisticalTest._compute_paired_power(dz, n, alpha=0.05)

        return stat, p_val, mean_diff, sem_diff, effect_r, power

    # ========================== MAIN COMPARISON SUITE ==========================

    def compare(self, model_a, model_b, weight, output_stream=None):
        def write(text=""):
            print(text)
            if output_stream is not None:
                output_stream.write(text + "\n")

        n_subj = len(self.videos)
        write("\n" + "#" * 105)
        write(f" CLINICAL STATISTICAL TEST SUITE: [{model_a}] vs. [{model_b}]")
        write(f" Settings: Weight = {weight}, N = {n_subj} subjects, ID Threshold = {self.id_threshold}")
        write("#" * 105)

        # Retrieve PD-relevant indices for the selected weight
        pd_idx = self.pd_aus.get(weight, [])
        fps = getattr(self.args, 'fps', 30.0)
        n_seeds = self.args.num_seed

        # ---------------------------------------------------------------------
        # 1. UNIFIED VIDEO-LEVEL AGGREGATION LOOP (ALL METRICS IN A SINGLE PASS)
        # ---------------------------------------------------------------------
        # OpenGraphAU containers (Shape: num_videos x 25)
        og_loss_a, og_loss_b = [], []
        og_vel_a, og_vel_b   = [], []
        og_corr_a, og_corr_b = [], []
        og_ccc_a, og_ccc_b   = [], []
        og_agr_a, og_agr_b   = [], []

        # AU45 containers (Shape: num_videos)
        of_loss_a, of_loss_b = [], []
        of_vel_a, of_vel_b   = [], []
        of_corr_a, of_corr_b = [], []
        of_ccc_a, of_ccc_b   = [], []
        of_agr_a, of_agr_b   = [], []
        br_err_a, br_err_b   = [], []
        bd_err_a, bd_err_b   = [], []

        for video in self.videos:
            # Per-video seed aggregators (OpenGraphAU)
            v_og_loss_a = 0.0; v_og_loss_b = 0.0
            v_og_vel_a  = 0.0; v_og_vel_b  = 0.0
            v_og_corr_a = 0.0; v_og_corr_b = 0.0
            v_og_ccc_a  = 0.0; v_og_ccc_b  = 0.0
            v_og_agr_a  = 0.0; v_og_agr_b  = 0.0

            # Per-video seed aggregators (AU45)
            v_of_loss_a = 0.0; v_of_loss_b = 0.0
            v_of_vel_a  = 0.0; v_of_vel_b  = 0.0
            v_of_corr_a = 0.0; v_of_corr_b = 0.0
            v_of_ccc_a  = 0.0; v_of_ccc_b  = 0.0
            v_of_agr_a  = 0.0; v_of_agr_b  = 0.0
            v_br_err_a  = 0.0; v_br_err_b  = 0.0
            v_bd_err_a  = 0.0; v_bd_err_b  = 0.0

            real_og = self.data['og']['real'][video][0]       # (T, 25)
            real_45  = np.squeeze(self.data['of']['real'][video][0][:, -1])
            for i in range(n_seeds):
                # ----------------- A. OpenGraphAU Processing -----------------
                
                mod_a_og = self.data['og'][model_a][video][i]     # (T, 25)
                mod_b_og = self.data['og'][model_b][video][i]     # (T, 25)

                # 1. MAE Loss
                v_og_loss_a += np.mean(np.abs(mod_a_og - real_og), axis=0) / n_seeds
                v_og_loss_b += np.mean(np.abs(mod_b_og - real_og), axis=0) / n_seeds

                # 2. Velocity Loss (d/dt)
                d_real_og = np.diff(real_og, axis=0)
                d_a_og    = np.diff(mod_a_og, axis=0)
                d_b_og    = np.diff(mod_b_og, axis=0)
                v_og_vel_a += np.mean(np.abs(d_a_og - d_real_og), axis=0) / n_seeds
                v_og_vel_b += np.mean(np.abs(d_b_og - d_real_og), axis=0) / n_seeds

                # 3. Pearson Correlation
                v_og_corr_a += self.compute_pearson_corr(mod_a_og, real_og) / n_seeds
                v_og_corr_b += self.compute_pearson_corr(mod_b_og, real_og) / n_seeds

                # 4. Lin's CCC
                v_og_ccc_a += self.compute_ccc(mod_a_og, real_og) / n_seeds
                v_og_ccc_b += self.compute_ccc(mod_b_og, real_og) / n_seeds

                # 5. Directional Agreement
                v_og_agr_a += self.compute_directional_agreement(d_a_og, d_real_og) / n_seeds
                v_og_agr_b += self.compute_directional_agreement(d_b_og, d_real_og) / n_seeds

                # ----------------- B. AU45 (OpenFace) Processing --------------
                
                mod_a_45 = np.squeeze(self.data['of'][model_a][video][i][:, -1])
                mod_b_45 = np.squeeze(self.data['of'][model_b][video][i][:, -1])

                # 1. MAE Loss
                v_of_loss_a += np.mean(np.abs(mod_a_45 - real_45)) / n_seeds
                v_of_loss_b += np.mean(np.abs(mod_b_45 - real_45)) / n_seeds

                # 2. Velocity Loss
                d_real_45 = np.diff(real_45)
                d_a_45    = np.diff(mod_a_45)
                d_b_45    = np.diff(mod_b_45)
                v_of_vel_a += np.mean(np.abs(d_a_45 - d_real_45)) / n_seeds
                v_of_vel_b += np.mean(np.abs(d_b_45 - d_real_45)) / n_seeds

                # 3. Pearson Correlation
                std_r = np.std(real_45)
                std_a = np.std(mod_a_45)
                std_b = np.std(mod_b_45)
                c_a = np.corrcoef(mod_a_45, real_45)[0, 1] if (std_a * std_r > 1e-7) else 0.0
                c_b = np.corrcoef(mod_b_45, real_45)[0, 1] if (std_b * std_r > 1e-7) else 0.0
                v_of_corr_a += c_a / n_seeds
                v_of_corr_b += c_b / n_seeds

                # 4. Lin's CCC & Directional Agreement
                v_of_ccc_a += self.compute_ccc(mod_a_45, real_45) / n_seeds
                v_of_ccc_b += self.compute_ccc(mod_b_45, real_45) / n_seeds
                v_of_agr_a += self.compute_directional_agreement(d_a_45, d_real_45) / n_seeds
                v_of_agr_b += self.compute_directional_agreement(d_b_45, d_real_45) / n_seeds

                # 5. Blink Dynamics (Rate & Duration Error)
                br_r, bd_r = self.compute_blink_metrics(real_45, fps=fps)
                br_a, bd_a = self.compute_blink_metrics(mod_a_45, fps=fps)
                br_b, bd_b = self.compute_blink_metrics(mod_b_45, fps=fps)
                v_br_err_a += np.abs(br_a - br_r) / n_seeds
                v_br_err_b += np.abs(br_b - br_r) / n_seeds
                v_bd_err_a += np.abs(bd_a - bd_r) / n_seeds
                v_bd_err_b += np.abs(bd_b - bd_r) / n_seeds

            # Append subject-level results
            og_loss_a.append(v_og_loss_a); og_loss_b.append(v_og_loss_b)
            og_vel_a.append(v_og_vel_a);   og_vel_b.append(v_og_vel_b)
            og_corr_a.append(v_og_corr_a); og_corr_b.append(v_og_corr_b)
            og_ccc_a.append(v_og_ccc_a);   og_ccc_b.append(v_og_ccc_b)
            og_agr_a.append(v_og_agr_a);   og_agr_b.append(v_og_agr_b)

            of_loss_a.append(v_of_loss_a); of_loss_b.append(v_of_loss_b)
            of_vel_a.append(v_of_vel_a);   of_vel_b.append(v_of_vel_b)
            of_corr_a.append(v_of_corr_a); of_corr_b.append(v_of_corr_b)
            of_ccc_a.append(v_of_ccc_a);   of_ccc_b.append(v_of_ccc_b)
            of_agr_a.append(v_of_agr_a);   of_agr_b.append(v_of_agr_b)
            br_err_a.append(v_br_err_a);   br_err_b.append(v_br_err_b)
            bd_err_a.append(v_bd_err_a);   bd_err_b.append(v_bd_err_b)

        # Convert to numpy arrays
        og_loss_a, og_loss_b = np.asarray(og_loss_a), np.asarray(og_loss_b)
        og_vel_a,  og_vel_b  = np.asarray(og_vel_a),  np.asarray(og_vel_b)
        og_corr_a, og_corr_b = np.asarray(og_corr_a), np.asarray(og_corr_b)
        og_ccc_a,  og_ccc_b  = np.asarray(og_ccc_a),  np.asarray(og_ccc_b)
        og_agr_a,  og_agr_b  = np.asarray(og_agr_a),  np.asarray(og_agr_b)

        of_loss_a, of_loss_b = np.asarray(of_loss_a), np.asarray(of_loss_b)
        of_vel_a,  of_vel_b  = np.asarray(of_vel_a),  np.asarray(of_vel_b)
        of_corr_a, of_corr_b = np.asarray(of_corr_a), np.asarray(of_corr_b)
        of_ccc_a,  of_ccc_b  = np.asarray(of_ccc_a),  np.asarray(of_ccc_b)
        of_agr_a,  of_agr_b  = np.asarray(of_agr_a),  np.asarray(of_agr_b)
        br_err_a,  br_err_b  = np.asarray(br_err_a),  np.asarray(br_err_b)
        bd_err_a,  bd_err_b  = np.asarray(bd_err_a),  np.asarray(bd_err_b)

        # ---------------------------------------------------------------------
        # 2. MODULAR TABLE GENERATOR & WILCOXON RUNNER
        # ---------------------------------------------------------------------
        def build_and_write_table(section_title, metric_configs):
            write("\n" + "-" * 75)
            write(f" {section_title}")
            write("-" * 75)

            rows = []
            for name, v_a, v_b in metric_configs:
                w_stat, p_val, mean_diff, sem_diff, effect_r, power = self._run_wilcoxon(v_a, v_b)
                sig = ("***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "n.s.")
                rows.append({
                    "Metric": name,
                    f"{model_a} (Mean±SEM)": f"{np.mean(v_a):.4f} ± {stats.sem(v_a):.4f}",
                    f"{model_b} (Mean±SEM)": f"{np.mean(v_b):.4f} ± {stats.sem(v_b):.4f}",
                    f"Diff ({model_b} - {model_a})": f"{mean_diff:+.4f} ± {sem_diff:.4f}",
                    "W-Stat": f"{w_stat:.1f}",
                    "p-value": f"{p_val:.4e}",
                    "Sig.": sig,
                    "Effect r": f"{effect_r:.3f}",
                    "Power": f"{power:.3f}",
                })
            df = pd.DataFrame(rows)
            write(df.to_string(index=False))

        # ----------------- SECTION 1: PER-AU MAE LOSS -----------------
        per_au_configs = [(f"{au}_loss", og_loss_a[:, i], og_loss_b[:, i]) for i, au in enumerate(self.og_aus)]
        build_and_write_table("[Standard Evaluation] Per-AU MAE Loss", per_au_configs)

        # ----------------- SECTION 2: OPENGRAPH-AU GROUP EVALUATIONS --
        summary_og_configs = [
            ("total_au_loss (Lower)", np.mean(og_loss_a, axis=1), np.mean(og_loss_b, axis=1)),
            ("total_vel_loss (Lower)", np.mean(og_vel_a, axis=1), np.mean(og_vel_b, axis=1)),
            ("total_corr (Higher)", np.mean(og_corr_a, axis=1), np.mean(og_corr_b, axis=1)),
            ("total_ccc (Higher)", np.mean(og_ccc_a, axis=1), np.mean(og_ccc_b, axis=1)),
            ("total_agr (Higher)", np.mean(og_agr_a, axis=1), np.mean(og_agr_b, axis=1)),
        ]
        if len(pd_idx) > 0:
            summary_og_configs.extend([
                ("pd_au_loss (Lower)", np.mean(og_loss_a[:, pd_idx], axis=1), np.mean(og_loss_b[:, pd_idx], axis=1)),
                ("pd_vel_loss (Lower)", np.mean(og_vel_a[:, pd_idx], axis=1), np.mean(og_vel_b[:, pd_idx], axis=1)),
                ("pd_corr (Higher)", np.mean(og_corr_a[:, pd_idx], axis=1), np.mean(og_corr_b[:, pd_idx], axis=1)),
                ("pd_ccc (Higher)", np.mean(og_ccc_a[:, pd_idx], axis=1), np.mean(og_ccc_b[:, pd_idx], axis=1)),
                ("pd_agr (Higher)", np.mean(og_agr_a[:, pd_idx], axis=1), np.mean(og_agr_b[:, pd_idx], axis=1)),
            ])
        build_and_write_table("[Macro Evaluation] OpenGraphAU Aggregated Dynamics", summary_og_configs)

        # ----------------- SECTION 3: AU45 CLINICAL EVALUATION --------
        au45_configs = [
            ("AU45_loss (Lower)", of_loss_a, of_loss_b),
            ("AU45_vel_loss (Lower)", of_vel_a, of_vel_b),
            ("AU45_corr (Higher)", of_corr_a, of_corr_b),
            ("AU45_ccc (Higher)", of_ccc_a, of_ccc_b),
            ("AU45_agr (Higher)", of_agr_a, of_agr_b),
            ("AU45_blink_rate_err (Lower)", br_err_a, br_err_b),
            ("AU45_blink_dur_err (Lower)", bd_err_a, bd_err_b),
        ]
        build_and_write_table("[AU45 Evaluation] OpenFace Loss, Dynamics & Blink Features", au45_configs)

        # # ---------------------------------------------------------
        # # SECTION 3: H2 HYPOTHESIS - CLINICAL EQUIVALENCE & CCC
        # # ---------------------------------------------------------
        # write("\n" + "-" * 75)
        # write(" [H2] CLINICAL PRESERVATION (TOST Equivalence & Lin's CCC & Bland-Altman)")
        # write("-" * 75)

        # equiv_rows = []

        # all_candidate_metrics = [(m, self.agg_data[m][model_a], self.agg_data[m][model_b]) for m in self.agg_data.keys()]
        # if not self.args.pd and hasattr(self, 'agg_vec'):
        #     for m in self.agg_vec.keys():
        #         if weight in self.agg_vec[m]:
        #             all_candidate_metrics.append((
        #                 f"{m}_pd",
        #                 self.agg_vec[m][weight][model_a],
        #                 self.agg_vec[m][weight][model_b]
        #             ))

        # for metric_name, v_a, v_b in all_candidate_metrics:
        #     if metric_name == "id":
        #         continue  # Identity is tested under H1 (difference), not equivalence

        #     # Match clinical equivalence boundary delta
        #     base_key = metric_name.replace("_pd", "")
        #     delta = self.delta_map.get(base_key, self.args.default_delta)

        #     # 1. TOST Equivalence Test
        #     p_tost, mean_diff, ci_90 = self.run_tost(v_a, v_b, delta=delta)
        #     is_equivalent = "EQUIVALENT" if p_tost < 0.05 else "Non-Equiv."

        #     # 2. Lin's Concordance Correlation Coefficient (CCC)
        #     ccc_val = self.compute_ccc(v_a, v_b)

        #     # 3. Bland-Altman Limits of Agreement (LoA)
        #     bias, sd, loa_low, loa_high = self.run_bland_altman(v_a, v_b)

        #     equiv_rows.append({
        #         "Clinical Metric": metric_name,
        #         "Equiv. Margin (±δ)": f"±{delta:.3f}",
        #         "Mean Diff": f"{mean_diff:+.4f}",
        #         "90% CI for Diff": f"[{ci_90[0]:.4f}, {ci_90[1]:.4f}]",
        #         "TOST p-value": f"{p_tost:.4e}",
        #         "Equivalence Result": is_equivalent,
        #         "Lin's CCC": f"{ccc_val:.3f}",
        #         "Bland-Altman 95% LoA": f"[{loa_low:+.3f}, {loa_high:+.3f}]"
        #     })

        # df_equiv = pd.DataFrame(equiv_rows)
        # write(df_equiv.to_string(index=False))
        # write("\n" + "=" * 105 + "\n")
        # return df_wilcoxon, df_equiv


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()

    tester = StatisticalTest(args)

    output_file = args.out_path
    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        for m in args.non_base_models:
            w = args.weight_map.get(m, 'w1')
            print(m, w)
            tester.compare(model_a=args.base_model, model_b=m, weight=w, output_stream=f)

    print(f"\nAll clinical statistical results saved to:\n{output_file}")
