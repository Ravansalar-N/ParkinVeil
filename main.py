from finetune import Train
# from evaluation import Eval, Eval_ID
# from XGBoost import train as xgb_train
# from XGBoost import test as xgb_test
# from XGBoost import extract_au_weights
# from video_analysis_cache import extract_AU_features, Eval_video
from options.train_options import TrainOptions

# from video_evaluation import Eval_video
# from video_evaluation_clips import Eval_video


# from pd_analysis import extract_AU_features, extract_and_save_aus
import os


if __name__ == '__main__':
    opt         = TrainOptions().parse()
    os.makedirs(opt.out_root, exist_ok=True)

    if opt.phase == 'train':
        Train(opt)
    # elif opt.phase == 'test':
    #     if opt.pd_analysis:
    #         extract_AU_features(opt)
    #     else:
    #         # Eval(opt)
    #         # Eval_ID(opt)
    #         Eval_video(opt)
    #         # extract_and_save_aus(opt)
    #         # extract_AU_features(opt)
            
        