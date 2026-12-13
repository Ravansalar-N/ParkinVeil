import argparse
import json
import ast
import os
import re
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import matplotlib.cm as cm
from matplotlib.lines import Line2D
from plot_video import VideoPlots
from plot_loss import FramePlots
from plot_subjects import FrameSubjectPlots
# from plot_loss import plot_metrics, plot_group, plot_delta_static
# from plot_pd import plot_pd
from plot_id import plot_id

def parse_int_list(value):
    # accepts "1,2,4,5" or "[1,2,4,5]"
    value = value.strip().strip("[]")
    return [int(x.strip()) for x in value.split(",")]

def build_parser():
    parser = argparse.ArgumentParser(description="Plot runner")
    #-----models------
    parser.add_argument("--models", type=json.loads, help='map to models: folder_name: model_key')
    parser.add_argument("--non_base_models", nargs="+", help='list of non base models keys')
    parser.add_argument("--base_model", type=str, help='base model key')

    # --- paths ---
    parser.add_argument("--out_dir",          default="output/weights_exp")
    parser.add_argument("--base_dir",         default="output/test_samples", help='dir to test samples root folder')
    parser.add_argument("--id_root",          default="./id_imgs")
    parser.add_argument("--pd_results_path",  default="output/xgboost_results_pcgrad.csv")
    parser.add_argument("--pd_loss_path",     default="output/PD_loss_pcgrad.csv")
    parser.add_argument("--au_weights_paths",  nargs='+',  type=str, default=[], help='list of au_weights paths' )

    # --- scalars ---
    parser.add_argument("--numAU",     type=int, default=25)
    parser.add_argument("--num_seed",  type=int, default=5)
    parser.add_argument("--group_names", nargs='+', type=str, default=[], help='list of groups names')


    # --- AU list ---
    parser.add_argument(
        "--aus",
        type=parse_int_list,
        default="1,2,4,5,6,7,9,10,11,12,13,14,15,16,17,18,19,20,22,23,24,25,26,27,32",
        metavar="INT_LIST",
        help="comma-separated AU indices, e.g. 1,2,4,5",
    )

    # --- groups (JSON dictionary of integer lists) ---
    parser.add_argument(
        "--groups",
        type=json.loads,
        default='{"PD_related":[0,2,3,4,9,21,22],"Swap_related":[1,6,7,10,11,12,14,15,16,17,18,19,20,23],"Non_critical":[5,8,13,24]}',
        metavar="JSON",
        help='e.g. \'{"PD_related":[0,2],"Swap_related":[1,6],"Non_critical":[5]}\'',
    )

    # --- metric lists (KEY=VALUE pairs or JSON) ---
    parser.add_argument(
        "--scalar_metrics",
        nargs="+",
        default=["id", "au", "feat", "rec"],
        metavar="METRIC",
    )

    parser.add_argument(
        "--vec_metrics",
        nargs="+",
        default=["pau", "agr"],
        metavar="METRIC",
    )
    parser.add_argument(
        "--vec2sc_metrics",
        nargs="+",
        default=["agr", "pau"],
        metavar="METRIC",
    )
    parser.add_argument(
        "--comparison_metrics",
        nargs="+",
        default=["id", "feat", "rec", "agr"],
        metavar="METRIC",
    )
    parser.add_argument(
        "--delta_metrics",
        nargs="+",
        default=["pau_vec"],
        metavar="METRIC",
    )

    # --- flags ---
    parser.add_argument('--load_au_weights', action='store_true', default=False)

    parser.add_argument("--frame", action="store_true", default=False, help="enable frame level plots")
    parser.add_argument("--video", action="store_true", default=False, help="enable video level plots")
    
    parser.add_argument('--group', action='store_true', default=False)
    parser.add_argument('--delta_group', action='store_true', default=False)
    parser.add_argument('--delta', action='store_true', default=False)
    parser.add_argument('--bar', action='store_true', default=False)
    parser.add_argument('--comparison', action='store_true', default=False)


    parser.add_argument('--pd', action='store_true', default=False)
    parser.add_argument('--id', action='store_true', default=False)


    return parser


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    if args.frame:
        # plot = FrameSubjectPlots(args)
        plot = FramePlots(args)
        if args.pd:
            plot.plot_pd()
    else:
        plot = VideoPlots(args)
    if args.bar:
        plot.plot_bar()
    if args.comparison:
        plot.plot_comparison()
    if args.group:
        plot.plot_group()
    if args.delta:
        plot.plot_delta()
    if args.delta_group:
        plot.plot_delta_group()
    if args.id:
        plot_id(args)

    
