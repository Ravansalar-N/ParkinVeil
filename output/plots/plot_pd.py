import os
import json
import re
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import matplotlib.cm as cm
from matplotlib.lines import Line2D
from plot_tools import plot_bar

import json

def collect_experiment_data(base_dir, models, 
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

def process_statistics(data, models, scalar_metrics, vec_metrics):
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

def plot_pd(args):
    num_charts = 0
    models = args.models
    data = collect_experiment_data(args.base_dir, models, 
                                    args.scalar_metrics, 
                                    args.vec_metrics, 
                                    args.vec2sc_metrics, 
                                    'loss_log.json', 
                                    num_seed=args.num_seed, 
                                    numAU=args.numAU
                                    )

    vec_metrics = [k for k in data.keys() if 'vec' in k]
    scalar_metrics = [k for k in data.keys() if 'vec' not in k]

    data_m, data_sd = process_statistics(data, models.values(), scalar_metrics, vec_metrics)

    # xgboost_results -----------------------------------------

    df_xgb = pd.read_csv(args.pd_results_path).set_index('swap_model')
    mean_cols = [c for c in df_xgb.columns if c.endswith('_mean')]

    for col in mean_cols:
        metric_name = col.replace('_mean', '')
        std_col = f'{metric_name}_std'
        title = f'{metric_name} across Models'
        y = df_xgb[col]
        yerr = df_xgb[std_col].fillna(0) if std_col in df_xgb.columns else None
        plot_bar(y, y_label=metric_name, title=title, save_path=f'{args.out_dir}/{metric_name}_bar.png', err=yerr)
        num_charts += 1
        # print(f'{metric_name} saved')

    
    #   PD_loss --------------------------------------------------------
    df_loss = pd.read_csv(args.pd_loss_path).set_index('swap_model')

    fig, ax = plt.subplots(figsize=(10, 6))
    yerr = df_loss['pd_loss_std'].fillna(0)
    y = df_loss['pd_loss_mean']
    title = 'PD MAE Loss across Models'
    plot_bar(y, y_label='pd_mae_loss', title=title, save_path=f'{args.out_dir}/PD_MAE_bar.png', err=yerr)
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

    num_color = len(models.values())
    colors = [cm.tab20(i / num_color) for i in range(num_color)]
    color_handles = [
        Line2D([0], [0], marker='o', linestyle='None',
            markerfacecolor=colors[i], markeredgecolor=colors[i],
            color='none', markersize=8, label=name)
        for i, name in enumerate(models)
    ]

    for title_name, col_m, col_sd, src_df, x_label, file_suffix in pd_comparisons:
        fig, ax = plt.subplots(figsize=(8, 6))
        col = col_m.replace('_mean', '')
        for i, name in enumerate(models.values()):
            
            if name not in src_df.index:
                continue

            y_m = data_m['pau'][name]
            y_sd = data_sd['pau'][name]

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
            f'{args.out_dir}/{file_suffix}.png', dpi=300, bbox_inches='tight'
        )
        plt.close(fig)
        num_charts += 1


    print(f'{num_charts} PD charts saved')
