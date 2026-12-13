python cache.py

for f in 1 2 3 4 5; do
  python eval13.py base_m$f 1 pm1 ./checkpoints/atefeh/base/simswap_base_fold$f.pth
done

for f in 1 2 3 4 5; do
  python eval13.py nfs_m$f  1 pm1 ./checkpoints/atefeh/neuro/neurofaceswap_fold$f.pth
done

python analysis15.py

python clf15.py


# python pd_analysis.py \
#   --root_video YT_ws/video_samples_train/fold1 \
#   --out_root YT_ws/video_samples_train/fold1 \
#   --run_name ''


# python make_clips.py \
#   --root_video YT_ws/video_samples_train/fold1 \
#   --folds YT_ws/folds_video_samples_train.csv \
#   --k 100 \
#   --out_root YT_ws/clips_train


# python make_clips.py --root_video YT_ws/video_samples_train \
#   --folds <csv: subject_id,fold> --k 100 --select motion --out_root <W>/video_samples

