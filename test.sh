set -e
# extract au weights based on their importance in xgboost
# python pd_analysis.py \
#     --root_video ../UT_data/train \
#     --out_root ../UT_data/train \
#     --run_name '' 


# python pd_analysis.py \
#     --root_video ../UT_data/test \
#     --out_root ../UT_data/test \
#     --run_name '' 

# python pd_features_active.py \
#     --npy_dir ../UT_data/train \
#     --out_csv ../UT_data/train/train_features_act.csv

# python pd_features_active.py \
#     --npy_dir ../UT_data/test \
#     --out_csv ../UT_data/test/test_features_act.csv

python pd_features_active.py \
    --npy_dir video_samples \
    --out_csv video_samples/sample_features_act.csv

# python pd_cv.py --csv ../UT_data/train/train_features_act.csv ../UT_data/test/test_features_act.csv \
#     --tasks E01,E02,E03,E04,E05,E06,E07,E08,E09,E10 \
#     --family_sets 'var7;lvl;std;amp;vel;act;glob;all;task_only;meta' \
#     --out_csv cv_scores_all.csv \
#     --n_repeats 20 --n_perm 1000

# python pd_cv.py --csv ../UT_data/train/train_features_act.csv ../UT_data/test/test_features_act.csv \
#     --tasks E01,E02,E03,E04,E05,E06,E07,E08,E09,E10 \
#     --family_sets 'avar7;alvl;astd;aamp;avel;aact;glob;all;task_only;meta' \
#     --out_csv cv_scores_active.csv \
#     --n_repeats 20 --n_perm 1000


for i in 1 2 3 4 5; do
    python pd_features_active.py --npy_dir video_samples/fold$i \
        --out_csv video_samples/fold${i}/fold_features_act.csv
done

for i in 1 2 3 4 5; do 
    python main.py \
        --phase train \
        --lambda_au_factor 1 \
        --lambda_vel_factor 0 \
        --lambda_corr_factor 0 \
        --lr 0.00002 \
        --sample_freq 200 \
        --model_freq 200 \
        --eval_freq 1 \
        --log_frep 50 \
        --total_step 200 \
        --fold $i \
        --run_name f1_whand_fold$i \
        --out_root ./output/test_samples \
        --load_lambda_au \
        --lambda_au_path ./output/xgboost/au_weights_hand.npy

    python main.py \
        --phase test \
        --load_pretrain ./checkpoints/finetune/f1_whand_fold$i \
        --run_name f1_whand_fold$i \
        --out_root ./output/test_samples \
        --clip_dir video_samples/fold$i \
        --which_epoch 200
    
    python pd_features_active.py --npy_dir output/test_samples/f1_whand_fold$i \
        --out_csv output/test_samples/f1_whand_fold${i}/swap_features_act.csv \
        --mask_dir video_samples/fold$i

done

for i in 1 2 3 4 5; do
  T=""
  for j in 1 2 3 4 5; do
    [ $j -ne $i ] && T="$T video_samples/fold${j}/fold_features_act.csv"
  done
  python compare_swap.py --train $T \
     --real video_samples/fold${i}/fold_features_act.csv \
     --swap output/test_samples/f1_wfold_fold${i}/swap_features_act.csv \
     --fams lvl,alvl,std,astd,amp,aamp,act,aact,var7,avar7,vel,avel \
     --dump results/dump_f1wfold_fold${i}.csv \
     --contrib results/contrib_f1wfold_fold${i}.csv \
     --out results/summary_f1wfold_fold${i}.csv
done
# lvl,alvl,std,astd,amp,aamp,act,aact,
python aggregate_folds.py \
    -i results/dump_f1wfold_fold1.csv \
        results/dump_f1wfold_fold2.csv \
        results/dump_f1wfold_fold3.csv \
        results/dump_f1wfold_fold4.csv \
        results/dump_f1wfold_fold5.csv \
    -o results/aggregate_f1wfold.csv

# python neutral_vs_active.py --real ../UT_data/test --swap output/aus/au0_w_s1 --thr 0.003
#output/test_samples/base_s2/swap_features_act.csv output/test_samples/base_s3/swap_features_act.csv \

python compare_models_stat.py \
    --models base f1_wall \
    --dump-models base f1 \
    --num-folds 5 \
    --out-dir results/model_comparison/base_vs_f1wall \
    --output base_vs_f1wall.csv \
    --identity-threshold 0.5 --identity-ni-margin 0.1

python compare_openface.py --models f1_wall f1_wfold --num-folds 5 \
  --iterations 10000 --out-dir results/openface_f1wall_vs_f1wfold


python XGBoost_CV.py \
    --out_dir output/xgboost \
    --train_root ../UT_data/train \
    --test_root ../UT_data/test \
    --numAU 25 \
    --extract_au_weights \
    --beta 1 \
    --w_min 3 \
    --w_max 12 \
    --w_eye 0 \
    --w_name w1


for i in 1 2 3 4 5; do 
    # python main.py \
    #     --phase train \
    #     --lambda_au_factor 1 \
    #     --lambda_vel_factor 0 \
    #     --lambda_corr_factor 0 \
    #     --lr 0.00002 \
    #     --sample_freq 200 \
    #     --model_freq 200 \
    #     --eval_freq 5 \
    #     --log_frep 50 \
    #     --total_step 200 \
    #     --run_name f1_w1_new_s$i \
    #     --out_root ./output/test_samples
        # --load_lambda_au \
        # --lambda_au_path ./output/xgboost/au_weights_w1.npy \
    # python main.py \
    #     --phase test \
    #     --load_pretrain ./checkpoints/finetune/f1_w1_new_s$i \
    #     --run_name f1_w1_new_s$i \
    #     --out_root ./output/test_samples \
    #     --root_video ../UT_data/test \
    #     --pd_analysis_for_swap \
    #     --which_epoch 100
    
    # python pd_features_active.py --npy_dir output/test_samples/f1_w1_new_s$i \
    #     --out_csv output/test_samples/f1_w1_new_s${i}/swap_features_act.csv \
    #     --mask_dir ../UT_data/test

done
# done
# to see the training flow in mlflow run this:
# mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
# extract aus


python make_clips.py --root_video ../UT_data --folds folds.csv --k 100 --out_root video_samples

python video_evaluation_clips.py --clip_dir video_samples/fold0 ...

python XGBoost_folds.py \
  --clips video_samples/fold1/fold_features_act.csv \
        video_samples/fold2/fold_features_act.csv \
        video_samples/fold3/fold_features_act.csv \
        video_samples/fold4/fold_features_act.csv \
        video_samples/fold5/fold_features_act.csv \
  --folds folds.csv \
  --fams lvl,std,amp,var7,vel,act \
  --out_dir output/xgb_folds


python demo.py --video demo_videos/video24_final.mp4 \
    --phase test \
    --load_pretrain ./checkpoints/finetune/base_fold1 \
    --which_epoch 200 \
    --identity id_imgs/ronaldo.jpg \
    --output results/videos/video24_final-ronaldo-base.mp4
