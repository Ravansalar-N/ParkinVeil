import os
import json
import numpy as np
import pandas as pd
from scipy import stats
import argparse


def build_parser():
    parser = argparse.ArgumentParser(description="Statistical Analysis Runner")
    # ----- models -----
    parser.add_argument('--dataset', type=str, default="../UT_data_images_cropped",
                        help='path to the face swapping dataset')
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

    # --- metric lists ---
    parser.add_argument("--scalar_metrics", nargs="+",
                        default=["id", "feat", "rec"], metavar="METRIC")
    parser.add_argument("--vec_metrics", nargs="+",
                        default=["pau", "agr"], metavar="METRIC")
    parser.add_argument("--vec2sc_metrics", nargs="+",
                        default=["agr", "pau"], metavar="METRIC")

    parser.add_argument("--weights", nargs="+",
                        default=["w0", "w1"], metavar="METRIC")

    # --- Flags ---
    parser.add_argument("--frame", action="store_true", default=False, help="enable frame level analysis")
    parser.add_argument("--video", action="store_true", default=False, help="enable video level analysis")
    parser.add_argument("--pd", action="store_true", default=False, help="enable pd analysis")

    
    return parser


class StatisticalTest:
    def __init__(self, args):
        self.args = args
        self.models = args.models
        self.weights = args.weights
        self.subjects = sorted(os.listdir(os.path.join(args.dataset, 'test')))
        self.numAU = args.numAU
        
        # Extract PD indices for each weight, limited to numAU
        self.pd_aus = {w: [] for w in self.weights}
        for n in self.weights:
            w_arr = np.load(f'{args.weight_dir}/au_weights_{n}.npy')
            self.pd_aus[n] = [idx for idx, val in enumerate(w_arr) if (9 <= val <= 12 and idx < self.numAU)]
        if args.frame:
            self.data = self.collect_experiment_data(
                args.base_dir, self.models,
                args.scalar_metrics, args.vec_metrics, args.vec2sc_metrics,
                'loss_log.json', args.num_seed, args.numAU
            )
            self.agg_data, self.agg_vec = self.aggregate_seeds()
        elif args.video:
            self.data = self.collect_video_data(
                args.base_dir, self.models,
                args.scalar_metrics, args.vec_metrics, args.vec2sc_metrics,
                'video_log.json', args.num_seed, args.numAU
            )
            self.agg_data, self.agg_vec = self.aggregate_seeds()
        elif args.pd:
            self.agg_data = self.collect_pd_data(pd_loss_path=args.pd_loss_path)
        else:
            print('No flag determined: frame or video?')
            return


    def collect_experiment_data(self, base_dir, models,
                                scalar_metrics=[], vec_metrics=[],
                                vec2sc_metrics=[], json_name='loss_log.json',
                                num_seed=5, numAU=25):
        data_vec = {f'{k}_vec': {m: {s: [] for s in self.subjects} for m in models.values()} 
                    for k in vec_metrics}
        data_sc = {k: {m: {s: [] for s in self.subjects} for m in models.values()}
                   for k in scalar_metrics + vec2sc_metrics}
        data = {**data_sc, **data_vec}

        all_folders = os.listdir(base_dir)

        for s in range(1, num_seed + 1):
            for m, key in models.items():
                prefix = f"{m}{s}".lower()
                for folder in all_folders:
                    if folder.lower().startswith(prefix):
                        json_path = os.path.join(base_dir, folder, json_name)
                        if not os.path.exists(json_path):
                            continue
                        with open(json_path, "r", encoding="utf-8") as f:
                            records = json.load(f)[:-1]

                        for item in records:
                            sbj = item.get('subject')
                            if sbj not in self.subjects:
                                continue
                            for d in scalar_metrics:
                                data[d][key][sbj].append(item.get(f"loss1_{d}_m"))
                            for d in vec2sc_metrics:
                                data[d][key][sbj].append(
                                    np.mean(item.get(f"loss1_{d}_m")[:numAU])
                                )
                            for d in vec_metrics:
                                data[f'{d}_vec'][key][sbj].append(
                                    np.array(item.get(f"loss1_{d}_m")[:numAU])
                                )
        return data

    def collect_video_data(self, base_dir, models,
                                scalar_metrics=[], vec_metrics=[],
                                vec2sc_metrics=[], json_name='video_log.json',
                                num_seed=5, numAU=25):
        data_vec = {f'{k}_vec': {m: {s: [] for s in self.subjects} for m in models.values()} 
                    for k in vec_metrics}
        data_sc = {k: {m: {s: [] for s in self.subjects} for m in models.values()}
                   for k in scalar_metrics + vec2sc_metrics}
        data = {**data_sc, **data_vec}

        all_folders = os.listdir(base_dir)

        for s in range(1, num_seed + 1):
            for m, key in models.items():
                prefix = f"{m}{s}".lower()
                for folder in all_folders:
                    if folder.lower().startswith(prefix):
                        json_path = os.path.join(base_dir, folder, json_name)
                        if not os.path.exists(json_path):
                            continue
                        with open(json_path, "r", encoding="utf-8") as f:
                            records = json.load(f)

                        for name, value in records.items():

                            sbj = name.rsplit('-', 1)[0]
                            
                            if sbj not in self.subjects:
                                continue
                            for d in scalar_metrics:
                                data[d][key][sbj].append(value.get(d))
                            for d in vec2sc_metrics:
                                data[d][key][sbj].append(
                                    np.mean(value.get(d)[:numAU])
                                )
                            for d in vec_metrics:
                                data[f'{d}_vec'][key][sbj].append(
                                    np.array(value.get(d)[:numAU])
                                )
        
        return data


    def collect_pd_data(self, pd_loss_path='output/xgboost/pcw_exp/PD_loss_subjects.csv'):
        agg_data = {'PD_MAE': {m: np.zeros(len(self.subjects)) for m in self.models.values()}}

        df_xgb = pd.read_csv(pd_loss_path).set_index('swap_model')
       
        for m_key in self.models.values():
            for i, sbj in enumerate(self.subjects):
                agg_data['PD_MAE'][m_key][i] = df_xgb.loc[m_key, sbj] 
        
        return agg_data

    def aggregate_seeds(self):
        agg_data = {k: {m: np.zeros(len(self.subjects)) for m in self.models.values()}
                    for k in self.data.keys() if 'vec' not in k}
        agg_vec = {k: {w: {m: np.zeros(len(self.subjects)) for m in self.models.values()} for w in self.weights}
                   for k in self.data.keys() if 'vec' in k}
        
        for m_key in self.models.values():
            # Mean of scalar metrics
            for metric in agg_data.keys():
                for idx, sbj in enumerate(self.subjects):
                    vals = self.data[metric][m_key][sbj]
                    agg_data[metric][m_key][idx] = np.mean(vals)
            
            # Mean of vector metrics based on PD AUs for each weight
            for metric in agg_vec.keys():
                for w in self.weights:
                    selected_idx = self.pd_aus[w]
                    for idx, sbj in enumerate(self.subjects):
                        stack = np.stack(self.data[metric][m_key][sbj], axis=1)  # shape: (numAU, seeds)
                        mean_over_seeds = np.mean(stack, axis=1)
                        agg_vec[metric][w][m_key][idx] = np.mean(mean_over_seeds[selected_idx])

        return agg_data, agg_vec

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

    def compare(self, model_a, model_b, weight, output_stream=None):
        def write(text=""):
            print(text)
            if output_stream is not None:
                output_stream.write(text + "\n")

        n_subj = len(self.subjects)
        write("\n" + "=" * 98)
        write(f" Paired Wilcoxon Test: [{model_a}] vs. [{model_b}] (Weight: {weight}, N = {n_subj} subjects)")
        write("=" * 98)

        all_rows = []

        # 1. Add scalar and all-AU metrics
        for metric in self.agg_data.keys():
            v_a = self.agg_data[metric][model_a]
            v_b = self.agg_data[metric][model_b]
            w_stat, p_val, mean_diff, sem_diff, effect_r, power = self._run_wilcoxon(v_a, v_b)
            sig = ("***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "n.s.")

            all_rows.append({
                "Metric": metric,
                f"{model_a} (Mean±SEM)": f"{np.mean(v_a):.4f} ± {stats.sem(v_a):.4f}",
                f"{model_b} (Mean±SEM)": f"{np.mean(v_b):.4f} ± {stats.sem(v_b):.4f}",
                f"Diff ({model_b} - {model_a})": f"{mean_diff:+.4f} ± {sem_diff:.4f}",
                "W-Stat": f"{w_stat:.1f}",
                "p-value": f"{p_val:.4e}",
                "Sig.": sig,
                "Effect r": f"{effect_r:.3f}",
                "Power": f"{power:.3f}",
            })

        if not self.args.pd:
        
            for metric in self.agg_vec.keys():
                v_a = self.agg_vec[metric][weight][model_a]
                v_b = self.agg_vec[metric][weight][model_b]
                w_stat, p_val, mean_diff, sem_diff, effect_r, power = self._run_wilcoxon(v_a, v_b)
                sig = ("***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "n.s.")

                display_name = f"{metric}_pd"  # Example: pau_vec_pd and agr_vec_pd
                all_rows.append({
                    "Metric": display_name,
                    f"{model_a} (Mean±SEM)": f"{np.mean(v_a):.4f} ± {stats.sem(v_a):.4f}",
                    f"{model_b} (Mean±SEM)": f"{np.mean(v_b):.4f} ± {stats.sem(v_b):.4f}",
                    f"Diff ({model_b} - {model_a})": f"{mean_diff:+.4f} ± {sem_diff:.4f}",
                    "W-Stat": f"{w_stat:.1f}",
                    "p-value": f"{p_val:.4e}",
                    "Sig.": sig,
                    "Effect r": f"{effect_r:.3f}",
                    "Power": f"{power:.3f}",
                })

        df_all = pd.DataFrame(all_rows)
        write(df_all.to_string(index=False))
        write("")
        return df_all


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()

    tester = StatisticalTest(args)

    # os.makedirs(args.out_dir, exist_ok=True)
    # output_file = os.path.join(args.out_dir, "statistical_results.txt")
    output_file = args.out_path
    with open(output_file, "w", encoding="utf-8") as f:
        for m in args.non_base_models:
            w = args.weight_map[m]
            tester.compare(model_a=args.base_model, model_b=m, weight=w, output_stream=f)

    print(f"\nAll results saved to:\n{output_file}")
