import os
import json
import re
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import matplotlib.cm as cm
from matplotlib.lines import Line2D
from plot_tools import plot_bar, plot_comparison_2D
import math
import json

class FrameSubjectPlots:
    def __init__(self, args):
        self.args = args
        self.models = args.models
        self.subjects = ['HC-S37', 'HC-S38', 'PD-S01', 'PD-S02', 'total']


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
        data_vec = {f'{k}_vec': {s: {m: [] for m in models.values()} for s in self.subjects} for k in  vec_metrics}
        data_sc = {k: {s: {m: [] for m in models.values()} for s in self.subjects} for k in scalar_metrics + vec2sc_metrics}
        data = {**data_sc, **data_vec}

        all_folders = os.listdir(base_dir)

        for s in range(1, num_seed + 1):
            for m, key in models.items():
                prefix = f"{m}{s}".lower()
                
                for folder in all_folders:
                    
                    if folder.lower().startswith(prefix):
                        
                        json_path = os.path.join(base_dir, folder, json_name)
                        
                        with open(json_path, "r", encoding="utf-8") as f:
                            row = json.load(f)
                            # row_total = row[-1] #if isinstance(row, list) else row
                            rows = [item for item in row if item['subject'] in self.subjects]
                        
                        for row in rows:
                            sbj = row['subject']

                            for d in scalar_metrics:
                                val = row.get(f"loss1_{d}_avg", row.get(f"loss1_{d}_m"))
                                data[d][sbj][key].append(val)
                            for d in vec_metrics:
                                if d == 'pau':
                                    val = row.get(f"loss1_{d}_avg", row.get(f"loss1_per_au_m"))[:numAU]
                                else:
                                    val = row.get(f"loss1_{d}_avg", row.get(f"loss1_{d}_m"))[:numAU]
                                data[f'{d}_vec'][sbj][key].append(np.array(val))
                            for d in vec2sc_metrics:
                                if d == 'pau':
                                    val = row.get(f"loss1_{d}_avg", row.get(f"loss1_per_au_m"))[:numAU]
                                else:
                                    val = row.get(f"loss1_{d}_avg", row.get(f"loss1_{d}_m"))[:numAU]
                                data[d][sbj][key].append(np.mean(val))
        return data

    def process_statistics(self, data, models, scalar_metrics, vec_metrics):
        """Calculate the mean and standard deviation"""
        data_m = {k: {s: {m: [] for m in models} for s in self.subjects} for k in scalar_metrics + vec_metrics}
        data_sd = {k: {s: {m: [] for m in models} for s in self.subjects} for k in scalar_metrics + vec_metrics}

        for key in models:
            for sbj in self.subjects:
                for m in scalar_metrics:
                    vals = np.array(data[m][sbj][key])
                    data_m[m][sbj][key] = np.mean(vals)
                    data_sd[m][sbj][key] = np.std(vals)

                for m in vec_metrics:
                    stack = np.stack(data[m][sbj][key], axis=1)
                    data_m[m][sbj][key] = np.mean(stack, axis=1)
                    data_sd[m][sbj][key] = np.std(stack, axis=1)
                
        return data_m, data_sd

    def create_groups(self, data, groups, models, metrics):
        group = {k: {s: {m : [] for m in models} for s in self.subjects} for k in metrics}
        for k in models:
            for sbj in self.subjects:
                for m in metrics:
                    for v in groups.values():
                        group[m][sbj][k].append(np.mean(np.array(data[m][sbj][k][v])))
        return group

    def create_comparison_data(self, data_m, data_sd, models, metrics, num_color):
        data_set = {k: {s: {m: () for m in models} for s in self.subjects} for k in metrics}

        for m in models:
            for sbj in self.subjects:
                for d in metrics:
                    data_set[d][sbj][m] = (data_m[d][sbj][m], data_sd[d][sbj][m], data_m['pau'][sbj][m], data_sd['pau'][sbj][m])

        colors = [cm.tab20(i / num_color) for i in range(num_color)]
        color_handles = [
            Line2D([0], [0], marker='o', linestyle='None',
                markerfacecolor=colors[i], markeredgecolor=colors[i],
                color='none', markersize=8, label=name)
            for i, name in enumerate(models)
        ]

        markers = ['o', '*', '^', '+', 'D', 's', 'p', 'h', 'g']
        marker_handles = [
            Line2D([0], [0], marker=markers[j], linestyle='None',
                color='black', markerfacecolor='black',
                markeredgecolor='black', markersize=8, label=m)
                for j, m in enumerate(self.subjects)
                ]
        return data_set, colors, color_handles, markers, marker_handles

    def create_delta_data(self, data, base_model, non_base_models, metrics):
        delta = {k: {s: {m : [] for m in non_base_models} for s in self.subjects} for k in metrics}
        for k in non_base_models:
            for sbj in self.subjects:
                for m in metrics:
                    delta[m][sbj][k] = data[m][sbj][k] - data[m][sbj][base_model]
        return delta


    def plot_bar(self):
        num_charts = 0

        for m in self.scalar_metrics:
            dic_m = {}
            dic_sd = {}
            for sbj in self.subjects:
                vec_m = []
                vec_sd = []
                for k in self.models.values():
                    vec_m.append(self.data_m[m][sbj][k])
                    vec_sd.append(self.data_sd[m][sbj][k])
                dic_m[sbj] = vec_m
                dic_sd[sbj] = vec_sd

            df = pd.DataFrame(dic_m, index=self.models.values())
            err = pd.DataFrame(dic_sd, index=self.models.values())
            
            if 'agr' in m:
                title = f'{m}_higher is better'
            else:
                title = f'{m}_lower is better'

            plot_bar(df, y_label=m, title=title, save_path=f"{self.args.out_dir}/{m}_bar.png", err=err)
            num_charts += 1


        #agr_vec ----------------------------------------------------------------------------
        # if 'agr' in self.args.vec_metrics:
        #     df = pd.DataFrame(self.data_m['agr_vec'], index=self.args.aus)
        #     plot_bar(df, y_label=f'agreement_vector', title=f'agreement vector; higher is better', 
        #             x_label='AU number', save_path=f"{self.args.out_dir}/agreement_vector.png")
        #     num_charts += 1
        print(f'{num_charts} bar charts saved')
    
    def plot_comparison(self):
        num_charts = 0
        n = len(self.models.values())
        vs_au, colors, color_handles, markers, marker_handles = self.create_comparison_data(
            self.data_m, self.data_sd, self.models.values(), self.args.comparison_metrics, n
            )

        for  d in self.args.comparison_metrics:
            if 'agr' in d:
                x_label = 'AU agreement (Higher is better)'
            else:
                x_label = f'{d} Loss (Lower is better)'

            title = f'Trade-off: {d} vs. AU Preservation'
            
            plot_comparison_2D(vs_au[d], colors, color_handles, markers, marker_handles, x_label, title, save_path=f"{self.args.out_dir}/{d}-AU.png")
            num_charts += 1

        print(f'{num_charts} comparison charts saved')


    def plot_group(self):
        num_charts = 0
        
        for n, group in self.groups.items():
            data_group = self.create_groups(self.data_m, group, self.models.values(), self.vec_metrics)

            for m in self.vec_metrics:
                n_sbjs = len(self.subjects)
                n_cols = 4
                n_rows = math.ceil(n_sbjs / n_cols)

                fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows), squeeze=False)
                axes_flat = axes.flatten()

                for i, sbj in enumerate(self.subjects):
                    df = pd.DataFrame(data_group[m][sbj], index=group.keys())
                    sbj_title = f'Subject {sbj}'
                    
                    # Pass the axes for the corresponding subject
                    plot_bar(df, y_label=f'{m}' if i % n_cols == 0 else '', 
                            title=sbj_title, ax=axes_flat[i])

                # Hide any empty subplots
                for j in range(n_sbjs, len(axes_flat)):
                    axes_flat[j].set_visible(False)

                # Add a shared legend for the entire grid
                handles, labels = axes_flat[0].get_legend_handles_labels()
                fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.98), 
                        ncol=len(labels), frameon=True)

                overall_title = f"{m} group ({n}); {'higher' if 'agr' in m else 'lower'} is better"
                fig.suptitle(overall_title, y=1.02, fontsize=14, fontweight='bold')

                save_path = f"{self.args.out_dir}/{m}_group_{n}_subjects_grid.png"
                plt.savefig(save_path, dpi=300, bbox_inches="tight")
                plt.close()
                num_charts += 1
        print(f'{num_charts} group charts saved')
    
    def plot_delta_group(self):
        num_charts = 0
        for n, group in self.groups.items():
            delta_group = self.create_groups(self.delta, group, self.args.non_base_models, self.args.delta_metrics)
            
            for m in self.args.delta_metrics:
                n_sbjs = len(self.subjects)
                n_cols = 4
                n_rows = math.ceil(n_sbjs / n_cols)

                fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows), squeeze=False)
                axes_flat = axes.flatten()

                for i, sbj in enumerate(self.subjects):
                    df = pd.DataFrame(delta_group[m][sbj], index=group.keys())
                    sbj_title = f'Subject {sbj}'
                    
                    plot_bar(df, y_label=f'delta_{m}' if i % n_cols == 0 else '', 
                            title=sbj_title, ax=axes_flat[i])

                # Hide extra empty subplots
                for j in range(n_sbjs, len(axes_flat)):
                    axes_flat[j].set_visible(False)

                # A shared legend for the entire figure
                handles, labels = axes_flat[0].get_legend_handles_labels()
                fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.98), 
                        ncol=len(labels), frameon=True)

                overall_title = f"delta_{m} group ({n}); {'higher' if 'agr' in m else 'lower'} is better"
                fig.suptitle(overall_title, y=1.02, fontsize=14, fontweight='bold')

                save_path = f"{self.args.out_dir}/{m}_delta_group_{n}_subjects_grid.png"
                plt.savefig(save_path, dpi=300, bbox_inches="tight")
                plt.close()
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
