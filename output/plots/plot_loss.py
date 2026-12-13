import os
import json
import re
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import matplotlib.cm as cm
from matplotlib.lines import Line2D
from plot_tools import plot_bar, plot_comparison

import json

class FramePlots:
    def __init__(self, args):
        self.args = args
        self.models = args.models

        self.data = self.collect_experiment_data(args.base_dir, self.models, 
                                            args.scalar_metrics, 
                                            args.vec_metrics, 
                                            args.vec2sc_metrics, 
                                            'loss_log.json', 
                                            args.num_seed, 
                                            args.numAU
                                            )
        self.vec_metrics = [k for k in self.data.keys() if 'vec' in k]
        self.scalar_metrics = [k for k in self.data.keys() if 'vec' not in k]
        self.data_m, self.data_sd = self.process_statistics(self.data, self.models.values(), self.scalar_metrics, self.vec_metrics)
        if args.delta or args.delta_group:
            self.delta = self.create_delta_data(self.data_m, args.base_model, args.non_base_models, args.delta_metrics)

        if self.args.load_au_weights:
            self.groups = {}
            for i, p in enumerate(self.args.au_weights_paths):
                w = np.load(p)
                n = self.args.group_names[i]
                self.groups[n] = {'PD_related':   [idx for idx, val in enumerate(w) if 9 <= val <= 12],
                            'Swap_related': [idx for idx, val in enumerate(w) if 6 <= val <= 8],
                            'Non_critical': [idx for idx, val in enumerate(w) if 3 <= val <= 5]
                            }
        else:
            self.groups = self.args.groups

    def collect_experiment_data(self, base_dir, models, 
                                scalar_metrics=[], 
                                vec_metrics=[], 
                                vec2sc_metrics=[], 
                                json_name = 'loss_log.json', 
                                num_seed=5, 
                                numAU=25
                                ):
        #models: map: key:value
        data_vec = {f'{k}_vec': {m: [] for m in models.values()} for k in  vec_metrics}
        data_sc = {k: {m: [] for m in models.values()} for k in scalar_metrics + vec2sc_metrics}
        data = {**data_sc, **data_vec}

        all_folders = os.listdir(base_dir)

        for s in range(1, num_seed + 1):
            for m, key in models.items():
                prefix = f"{m}{s}".lower()
                
                for folder in all_folders:
                    if folder.lower().startswith(prefix):
                        json_path = os.path.join(base_dir, folder, json_name)
                        # print(folder)
                        with open(json_path, "r", encoding="utf-8") as f:
                            row = json.load(f)
                            row = row[-1] if isinstance(row, list) else row

                        for d in scalar_metrics:
                            data[d][key].append(row[f"loss1_{d}_avg"])
                        for d in vec_metrics:
                            data[f'{d}_vec'][key].append(np.array(row[f"loss1_{d}_avg"][:numAU]))
                        for d in vec2sc_metrics:
                            data[d][key].append(np.mean(row[f"loss1_{d}_avg"][:numAU]))
        return data

    def process_statistics(self, data, models, scalar_metrics, vec_metrics):
        """Calculate the mean and standard deviation"""
        data_m = {k: {m: [] for m in models} for k in scalar_metrics + vec_metrics}
        data_sd = {k: {m: [] for m in models} for k in scalar_metrics + vec_metrics}

        for key in models:
            # Process scalars
            for m in scalar_metrics:
                vals = np.array(data[m][key])
                data_m[m][key] = np.mean(vals)
                data_sd[m][key] = np.std(vals)

            # Process vectors
            for m in vec_metrics:
                stack = np.stack(data[m][key], axis=1)
                data_m[m][key] = np.mean(stack, axis=1)
                data_sd[m][key] = np.std(stack, axis=1)
                
        return data_m, data_sd

    def create_groups(self, data, groups, models, metrics):
        group = {k: {m : [] for m in models} for k in metrics}
        for k in models:
            for m in metrics:
                for v in groups.values():
                    group[m][k].append(np.mean(np.array(data[m][k][v])))
        return group

    def create_comparison_data(self, data_m, data_sd, models, metrics, num_color):
        data_set = {k: {m: () for m in models} for k in metrics}

        for m in models:
            for d in metrics:
                data_set[d][m] = (data_m[d][m], data_sd[d][m], data_m['pau'][m], data_sd['pau'][m])

        colors = [cm.tab20(i / num_color) for i in range(num_color)]
        color_handles = [
            Line2D([0], [0], marker='o', linestyle='None',
                markerfacecolor=colors[i], markeredgecolor=colors[i],
                color='none', markersize=8, label=name)
            for i, name in enumerate(models)
        ]
        return data_set, colors, color_handles

    def create_delta_data(self, data, base_model, non_base_models, metrics):
        delta = {k: {m : [] for m in non_base_models} for k in metrics}
        for k in non_base_models:
            for m in metrics:
                delta[m][k] = data[m][k] - data[m][base_model]
        return delta


    def plot_bar(self):
        num_charts = 0

        for m in self.scalar_metrics:
            vec_m = []
            vec_sd = []
            for k in self.models.values():
                vec_m.append(self.data_m[m][k])
                vec_sd.append(self.data_sd[m][k])
            dic_m = {m: vec_m}
            dic_sd = {m: vec_sd}

            df = pd.DataFrame(dic_m, index=self.models.values())
            err = pd.DataFrame(dic_sd, index=self.models.values())
            
            if 'agr' in m:
                title = f'{m}_higher is better'
            else:
                title = f'{m}_lower is better'

            plot_bar(df, y_label=m, title=title, save_path=f"{self.args.out_dir}/{m}_bar.png", err=err)
            num_charts += 1


        #agr_vec ----------------------------------------------------------------------------
        if 'agr' in self.args.vec_metrics:
            df = pd.DataFrame(self.data_m['agr_vec'], index=self.args.aus)
            plot_bar(df, y_label=f'agreement_vector', title=f'agreement vector; higher is better', 
                    x_label='AU number', save_path=f"{self.args.out_dir}/agreement_vector.png")
            num_charts += 1
        print(f'{num_charts} bar charts saved')
    
    def plot_comparison(self):
        num_charts = 0
        n = len(self.models.values())
        vs_au, colors, color_handles = self.create_comparison_data(self.data_m, self.data_sd, self.models.values(), self.args.comparison_metrics, n)

        for  d in self.args.comparison_metrics:
            if 'agr' in d:
                x_label = 'AU agreement (Higher is better)'
            else:
                x_label = f'{d} Loss (Lower is better)'

            title = f'Trade-off: {d} vs. AU Preservation'
            plot_comparison(vs_au[d], colors, color_handles, x_label, title, save_path=f"{self.args.out_dir}/{d}-AU.png")
            num_charts += 1

        print(f'{num_charts} comparison charts saved')


    def plot_group(self):
        num_charts = 0
        
        for n, group in self.groups.items():
            data_group = self.create_groups(self.data_m, group, self.models.values(), self.vec_metrics)

            for m in self.vec_metrics:
                # old weights
                df = pd.DataFrame(data_group[m], index=group.keys())
                if 'agr' in m:
                    title = f'{m} group; higher is better'
                else:
                    title = f'{m} group loss; lower is better'

                plot_bar(df, y_label=f'{m} group', title=title, save_path=f"{self.args.out_dir}/{m}_group_{n}.png")
                num_charts += 1
        print(f'{num_charts} group charts saved')
    
    def plot_delta_group(self):
        num_charts = 0
        for n, group in self.groups.items():
            delta_group = self.create_groups(self.delta, group, self.args.non_base_models, self.args.delta_metrics)
            for m in self.args.delta_metrics:
                df = pd.DataFrame(delta_group[m], index=group.keys())
                if 'agr' in m:
                    title = f'delta_{m} group; higher is better'
                else:
                    title = f'delta_{m} group loss; lower is better'

                plot_bar(df, y_label=f'delta_{m}_group', title=title, save_path=f"{self.args.out_dir}/{m}_delta_group_{n}.png")
                num_charts += 1

        print(f'{num_charts} delta group charts saved')


    def plot_delta(self):
        num_charts = 0

        for m in self.args.delta_metrics:
            df = pd.DataFrame(self.delta[m], index=self.args.aus)
            if 'agr' in m:
                title = f'delta_{m} vector; higher is better'
            else:
                title = f'delta_{m} vector; lower is better'
            
            plot_bar(df, y_label=f'delta_{m}_vector', title=title, save_path=f"{self.args.out_dir}/{m}_delta_vector.png", x_label='AU number')
            num_charts += 1

        print(f'{num_charts} delta charts saved')


    def plot_pd(self):
        num_charts = 0
        # xgboost_results -----------------------------------------

        df_xgb = pd.read_csv(self.args.pd_results_path).set_index('swap_model')
        mean_cols = [c for c in df_xgb.columns if c.endswith('_mean')]

        for col in mean_cols:
            metric_name = col.replace('_mean', '')
            std_col = f'{metric_name}_std'
            title = f'{metric_name} across Models'
            y = df_xgb[col]
            yerr = df_xgb[std_col].fillna(0) if std_col in df_xgb.columns else None
            plot_bar(y, y_label=metric_name, title=title, save_path=f'{self.args.out_dir}/{metric_name}_bar.png', err=yerr)
            num_charts += 1
            # print(f'{metric_name} saved')

        
        #   PD_loss --------------------------------------------------------
        df_loss = pd.read_csv(self.args.pd_loss_path).set_index('swap_model')

        fig, ax = plt.subplots(figsize=(10, 6))
        yerr = df_loss['pd_loss_std'].fillna(0)
        y = df_loss['pd_loss_mean']
        title = 'PD MAE Loss across Models'
        plot_bar(y, y_label='pd_mae_loss', title=title, save_path=f'{self.args.out_dir}/PD_MAE_bar.png', err=yerr)
        num_charts += 1

        # pd comparison plots------------------------------------

        pd_comparisons = [
            (
                'AUC',
                'auc_mean',
                'auc_std',
                df_xgb,
                'AUC Score (Higher is better)',
                'AUC-pAU',
            ),
            (
                'PD MAE Loss',
                'pd_loss_mean',
                'pd_loss_std',
                df_loss,
                'PD MAE Loss (Lower is better)',
                'pd_loss-pAU',
            ),
        ]

        num_color = len(self.models.values())
        colors = [cm.tab20(i / num_color) for i in range(num_color)]
        color_handles = [
            Line2D([0], [0], marker='o', linestyle='None',
                markerfacecolor=colors[i], markeredgecolor=colors[i],
                color='none', markersize=8, label=name)
            for i, name in enumerate(self.models.values())
        ]

        for title_name, col_m, col_sd, src_df, x_label, file_suffix in pd_comparisons:
            fig, ax = plt.subplots(figsize=(8, 6))
            col = col_m.replace('_mean', '')
            for i, name in enumerate(self.models.values()):
                
                if name not in src_df.index:
                    continue

                y_m = self.data_m['pau'][name]
                y_sd = self.data_sd['pau'][name]

                x_m = src_df.loc[name, col_m]
                x_sd = (
                    src_df.loc[name, col_sd]
                    if (col_sd in src_df.columns and pd.notna(src_df.loc[name, col_sd]))
                    else 0
                )
                ax.errorbar(
                    x_m,
                    y_m,
                    xerr=x_sd,
                    yerr=y_sd,
                    fmt='o',
                    capsize=5,
                    markersize=8,
                    color=colors[i],
                    label='_nolegend_',
                )

                # ax.annotate(name, (x_m, y_m), xytext=(5, 5), textcoords='offset points', fontsize=9)

            ax.legend(
                handles=color_handles,
                title='Models',
                loc='upper left',
                bbox_to_anchor=(1.02, 1.00),
                frameon=True,
            )

            ax.set_ylabel('pAU Loss (Lower is better)', fontsize=10)
            ax.set_xlabel(x_label, fontsize=10)
            ax.set_title(f'Trade-off: {title_name} vs. pAU Loss', fontsize=12)
            ax.grid(True, linestyle='--', alpha=0.6)

            plt.savefig(
                f'{self.args.out_dir}/{file_suffix}.png', dpi=300, bbox_inches='tight'
            )
            plt.close(fig)
            num_charts += 1


        print(f'{num_charts} PD charts saved')
