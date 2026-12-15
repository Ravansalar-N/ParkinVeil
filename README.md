This is the repository for ParkinVeil.

## Requirements
The provided `environment.yml` specifies Python 3.10 and a CUDA 13.0 PyTorch 2.10 development build, along with the other dependencies. Training, AU extraction, the demo, and evaluation require a compatible CUDA GPU and the model assets below.

You should download the required checkpoints from [here](https://drive.google.com/drive/folders/1D7_zySiN-ushhkzNzjO98yXTurs73WiT?usp=drive_link).

Copy `arcface_checkpoint.tar` into `./arcface_model`.

Copy `buffalo_l.zip` into `./insightface_func/models` and unzip it.

Copy `OpenGprahAU-ResNet50_second_stage.pth` and `resnet50-19c8e357.pth` into `./OpenGraphAU_ckp`.

Copy `79999_iter.pth` into `./parsing_model/checkpoint`.

Copy `people/` to `./checkpoints`.

## Prepare data for training

Set `root_dir` in `fold_split.py` to the directory containing the subject folders, then run `python fold_split.py` to create `subject_splits.json`. Set `SOURCE_ROOT` and `DEST_ROOT` in `preprocess_dataset.py`, then run it to crop the training images.

Create the one-based `folds.csv` needed by `make_clips.py` from the same splits:

```bash
python -c "import csv,json; d=json.load(open('subject_splits.json')); f=open('folds.csv','w',newline=''); w=csv.writer(f); w.writerow(['subject_id','fold']); [w.writerow([s,int(k.split('_')[-1])]) for k,v in d.items() for s in v['val']]; f.close()"
```

Verify that the CSV assigns each subject once, uses fold numbers 1 through 5, and matches the training folds.

## Prepare clips

Extract AU vectors for the original videos, then select one 100-frame clip per video. This command scans MP4 files directly inside `video_data/root` and saves AU `.npy` files there. Replace the path with your flat video directory. It requires the pretrained model assets:

```bash
python pd_analysis.py \
    --out_root video_data/root \
    --run_name '' \
    --phase test \
    --load_pretrain ./checkpoints/people \
    --which_epoch latest
```

Then make clips using the same video root and the one-based subject-to-fold CSV:

```bash
python make_clips.py \
    --root_video video_data/root \
    --folds folds.csv \
    --k 100 \
    --out_root video_samples
```

By default, `make_clips.py` selects a high-motion window using the real AUs and writes matching MP4 and AU `.npy` files under `video_samples/fold1` through `fold5`. It skips videos shorter than 100 frames or whose AU count differs from their frame count. AU extraction skips frames where no face is detected, so check the skipped-video report. Existing clips with a corresponding JSON file are reused.

## Extract AU weights
Train the `XGBoost` classifier on the five folds to compute AU weights:
```bash
python XGBoost_folds.py \
    --clip_dir video_samples \
    --out_dir output/xgb_folds
```
This writes `output/xgb_folds/au_weights_fold1.npy` through `au_weights_fold5.npy`, along with metrics and feature importance. It uses level, three-frame velocity, amplitude and their combination. 

## Train
To train ParkinVeil run:

```bash
for i in 1 2 3 4 5; do
    python main.py \
        --phase train \
        --dataset path/to/images/root \
        --expr_name finetune \
        --run_name run_name_fold$i \
        --out_root ./output/test_samples \
        --lambda_au_factor 1 \
        --eval_freq 1 \
        --fold $i \
        --lr 0.00002 \
        --model_freq 200 \
        --total_step 200 \
        --load_lambda_au \
        --lambda_au_path output/xgb_folds/au_weights_fold${i}.npy
done
```
With the defaults shown, checkpoints are saved under `./checkpoints/finetune/run_name_fold<i>/`, where `i` is the fold number. The evaluation below also requires a separately trained baseline checkpoint for each fold.

## Demo

Run `demo.py` from the repository root to replace the first detected face in each frame with the identity from a reference image. Frames without a detected face are kept unchanged. A CUDA-capable GPU and the model assets listed in Requirements are required.

```bash
python demo.py \
    --video /path/to/input.mp4 \
    --identity /path/to/reference_face.jpg \
    --output output/demo_swapped.mp4 \
    --phase test \
    --load_pretrain /path/to/checkpoint_directory \
    --which_epoch 200
```

Replace the video, identity image, and checkpoint directory paths. `--load_pretrain` is a directory containing `200_net_G.pth` for `--which_epoch 200`; use `--which_epoch latest` for `latest_net_G.pth`. Supply any other model options used for the trained checkpoint.

## Evaluation
Run from the repository root. Set `PROJECT_ROOT` to the absolute repository path and `EVAL_WORKSPACE` to the absolute workspace path, or replace the values marked `PATH TO CONFIGURE` in the scripts:

- In `common.py`, set `R` to the absolute repository path and `W` to the absolute evaluation workspace path. The workspace must contain `video_samples/fold1` through `video_samples/fold5`, with the evaluation clips in the corresponding folders. Reference caches are written to `W/step12/cache`, and predictions to `W/step15_paper/pred`.

- In `analysis15.py` and `clf15.py`, set `W` to the same workspace path as in `common.py`. Analysis also reads fold-specific AU weights from `./output/xgb_folds/au_weights_fold1.npy` through `au_weights_fold5.npy` generated before training.

- In the commands below, replace both checkpoint path patterns with the five baseline and five ParkinVeil generator checkpoint files. `$f` is replaced by fold numbers 1 through 5. `eval13.py` expects a generator `.pth` file; `demo.py` instead expects its containing directory.

- Put the target image at `R/id_imgs/ronaldo.jpg`, or set `TARGET` to another filename within `R/id_imgs`. The model assets listed in Requirements must also be present.

For example, if `video_samples` is in the repository root:

```bash
export PROJECT_ROOT="$PWD"
export EVAL_WORKSPACE="$PWD"
```

Then run:

```bash
python cache.py

for f in 1 2 3 4 5; do
  python eval13.py base_m$f "$f" pm1 /path/to/base_fold$f/200_net_G.pth
done

for f in 1 2 3 4 5; do
  python eval13.py nfs_m$f "$f" pm1 /path/to/parkinveil_fold$f/200_net_G.pth
done

python analysis15.py

python clf15.py
```

`analysis15.py` requires both `base_m1` through `base_m5` and `nfs_m1` through `nfs_m5` predictions. `pm1` specifies the generator input range; use `01` instead if that checkpoint was trained with inputs in [0, 1]. Each checkpoint is evaluated only on its matching held-out fold. `cache.py` writes real-clip reference data; `eval13.py` saves predictions under `W/step15_paper/pred` folder; `analysis15.py` combines the corresponding held-out predictions and writes aggregate tables to `W/step15_paper/out` and features to `W/step15_paper/local/feats.npz`; `clf15.py` evaluates the existing five folds and writes classifier tables to the same `out` directory. Its inner SVM cross-validation and bootstrap keep clips from the same subject together.

The swap-trained classifier uses out-of-fold swaps from the other folds for training. Those swaps were generated by the same fold checkpoints, which indicate that none of test samples are seen during training. 

Existing cache and prediction files are reused. If clips, target, checkpoints, or model assets change, use a fresh workspace or remove the corresponding stale outputs before rerunning.

## Experiment Tracking (MLflow)
To inspect training progression, losses, and artifacts in the MLflow dashboard:
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```
Navigate to http://localhost:5001 in your browser.
