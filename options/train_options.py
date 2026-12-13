from .base_options import BaseOptions
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from util import util

def str2bool(v):
    return v.lower() in ('true')
class TrainOptions(BaseOptions):
    
    def initialize(self):
        BaseOptions.initialize(self)
        # for displays
        self.parser.add_argument('--dataset', type=str, default="../UT_data_images_cropped", help='path to the face swapping dataset')
        self.parser.add_argument('--out_root', type=str, default="./output/test_samples", help='path to root of output where all results should be saved')

        self.parser.add_argument('--display_freq', type=int, default=10, help='frequency of showing training results on screen')
        self.parser.add_argument('--print_freq', type=int, default=100, help='frequency of showing training results on console')
        self.parser.add_argument("--log_frep", type=int, default=20, help='frequence for printing log information')
        self.parser.add_argument("--sample_freq", type=int, default=50, help='frequence for eval sampling')
        self.parser.add_argument("--test_freq", type=int, default=50, help='frequence for testing on one image ')
        self.parser.add_argument("--fold", type=int, default=1, help='fold number')
        self.parser.add_argument("--splits_path", type=str, default='subject_splits.json', help='json with {"fold_k": {"train": [...], "val": [...]}}')
        self.parser.add_argument("--sample_dir", type=str, default='./output/eval_samples', help='where training sample grids are saved')


        self.parser.add_argument("--model_freq", type=int, default=50, help='frequence for saving the model')
        self.parser.add_argument("--eval_freq", type=int, default=1, help='frequence for evaluating the model')

        self.parser.add_argument('--save_latest_freq', type=int, default=100, help='frequency of saving the latest results')
        self.parser.add_argument('--save_epoch_freq', type=int, default=10, help='frequency of saving checkpoints at the end of epochs')
        self.parser.add_argument('--no_html', action='store_true',default=True, help='do not save intermediate training results to [opt.checkpoints_dir]/[opt.name]/web/')
        self.parser.add_argument('--debug', action='store_true', help='only do one epoch and displays at each iteration')

        # for training
        self.parser.add_argument('--expr_name', type=str, default='finetune', help='name of the experiment. It decides where to store  models')
        self.parser.add_argument('--run_name', type=str, default='finetune', help='name of the MLflow run.')
        self.parser.add_argument('--clip_dir', type=str, default='video_sampls/fold1', help='evaluation clips dir.')

        self.parser.add_argument('--continue_train', action='store_true', help='continue training: load the latest model')
        self.parser.add_argument('--load_pretrain', type=str, default='./checkpoints/finetune', help='load the pretrained model from the specified location')
        self.parser.add_argument('--which_epoch', type=str, default='latest', help='which epoch to load? set to latest to use latest cached model')
        self.parser.add_argument('--phase', type=str, default='train', help='train, test')
        self.parser.add_argument('--niter', type=int, default=1000, help='# of iter at starting learning rate')
        self.parser.add_argument('--niter_decay', type=int, default=1000, help='# of iter to linearly decay learning rate to zero')
        self.parser.add_argument('--beta1', type=float, default=0.5, help='momentum term of adam')
        self.parser.add_argument('--lr', type=float, default=0.0002, help='initial learning rate for adam')
        self.parser.add_argument('--Gdeep', type=str2bool, default='False')


        # for discriminators        
        self.parser.add_argument('--num_D', type=int, default=2, help='number of discriminators to use')
        self.parser.add_argument('--n_layers_D', type=int, default=4, help='only used if which_model_netD==n_layers')
        self.parser.add_argument('--ndf', type=int, default=64, help='# of discrim filters in first conv layer')    
        self.parser.add_argument('--lambda_feat', type=float, default=2.0, help='weight for feature matching loss')
        self.parser.add_argument('--lambda_id', type=float, default=10.0, help='weight for id loss')
        self.parser.add_argument('--lambda_rec', type=float, default=15.0, help='weight for reconstruction loss')
        self.parser.add_argument('--lambda_GP', type=float, default=10.0, help='weight for gradient penalty loss')
        self.parser.add_argument('--lambda_eye', type=float, default=0.0, help='weight for eye patch loss')
        self.parser.add_argument('--lambda_au_indices', type=int, nargs='*', default=[])
        self.parser.add_argument('--lambda_au_values', type=float, nargs='*', default=[])
        self.parser.add_argument('--lambda_au_factor', type=float, default=1, help="weight for loss au")
        self.parser.add_argument('--lambda_vel_factor', type=float, default=1, help="weight for loss velocity of au")
        self.parser.add_argument('--lambda_corr_factor', type=float, default=1, help="weight for loss correlation of velocity of au")
        self.parser.add_argument('--au_threshold', type=float, default=0.3)
        self.parser.add_argument('--au_scale', type=float, default=100.0, help='scale applied to the per-AU and velocity losses (was hard-coded 100)')
        self.parser.add_argument('--seed', type=int, default=None, help='seed python/numpy/torch and the data loader; None keeps the old behaviour (loader 1234, other RNGs unseeded)')
        self.parser.add_argument('--grad_cos_freq', type=int, default=0, help='every N steps log cos(grad L_ID, grad L_AU) over netG params; 0 = off')
        # experiment flags (2026-11-30); every default keeps the old behaviour
        self.parser.add_argument('--input_range', type=str, default='pm1', choices=['pm1', '01'], help='value range fed to netG in training (people checkpoint was trained with 01)')
        self.parser.add_argument('--p_cross', type=float, default=-1, help='probability of a cross-identity step, using a derangement; <0 = old alternating scheme')
        self.parser.add_argument('--id_bank', type=str, default='', help='folder with identity images used as extra ID sources on cross-identity steps')
        self.parser.add_argument('--id_bank_exclude', nargs='*', default=['m5.png', 'f2.png', 'ronaldo.jpg'], help='files in --id_bank never used in training (evaluation identities)')
        self.parser.add_argument('--p_bank', type=float, default=0.5, help='per-sample probability of a bank identity on cross-identity steps')
        self.parser.add_argument('--rec_same_only', action='store_true', help='apply the reconstruction loss only on same-identity steps')
        self.parser.add_argument('--motion_sampling', type=float, default=0.0, help='probability of drawing the frame by AU distance from the subject median (0 = uniform)')
        self.parser.add_argument('--au_npy_dir', type=str, default='', help='folder with <video>.npy real AU arrays, needed by --motion_sampling')
        self.parser.add_argument('--seq_len', type=int, default=0, help='frames per sequence for the dynamics loss (0 = off)')
        self.parser.add_argument('--seq_stride', type=int, default=9, help='video-frame spacing inside a sequence (multiple of the crop stride)')
        self.parser.add_argument('--seq_subjects', type=int, default=4, help='sequences per step')
        self.parser.add_argument('--lambda_dyn', type=float, default=0.0, help='weight of the mean-removed AU loss over a sequence')
        self.parser.add_argument('--lambda_dyn_corr', type=float, default=0.0, help='weight of the (1 - temporal Pearson) AU loss over a sequence')
        self.parser.add_argument('--au_level_weight', type=float, default=1.0, help='multiplier on the per-frame absolute AU loss')
        # Model E (2026-12-02): pull swap colours toward the target identity's colours, cross-identity steps only
        self.parser.add_argument('--lambda_color_skin', type=float, default=0.0, help='weight of the skin chroma (Lab a,b) loss toward --color_ref_stats; 0 = off')
        self.parser.add_argument('--lambda_color_hair', type=float, default=0.0, help='weight of the hair colour (Lab L,a,b) loss toward --color_ref_stats; 0 = off')
        self.parser.add_argument('--train_pipeline', action='store_true', help='Model E v2: compute losses on the inference image (colour from the identity image + real eyes/mouth kept); rec loss before recolouring')
        self.parser.add_argument('--pipeline_keep', type=str, default='full', choices=['full', 'small', 'none'], help='with --train_pipeline: real-pixel keep mask; full = dilated eyes + mouth (Ev2), small = eye opening + inner lips (SK), none = Model G')
        self.parser.add_argument('--pipeline_parts', nargs='*', default=['hair', 'iris', 'skin'], help='regions recoloured by --train_pipeline')
        self.parser.add_argument('--color_ref_stats', type=str, default='', help='json with skin_ab and hair_lab means of the target identity (e.g. m5)')
        self.parser.add_argument('--lambda_au_path', type=str, default='./output/pd_plots/au_weights.npy', help='path to au weights')
        self.parser.add_argument('--load_lambda_au', action='store_true', help='if specified, loads au weights from specified path (instead of defining from scratch)')
        # self.parser.add_argument('--beta_xgb', type=float, default=0.5)

        self.parser.add_argument('--pcgrad', action='store_true', help='if specified, uses pcgrad for optimization')
        self.parser.add_argument('--save_video', action='store_true', help='if specified, saves swapped videos in evaluation')
        self.parser.add_argument('--pd_analysis', action='store_true', help='if specified, extracts AU features from videos')
        self.parser.add_argument('--pd_analysis_for_swap', action='store_true', help='if specified, extracts AU features from swaped videos')


        # self.parser.add_argument('--lambda_au_values', type=float, default=0)
        # self.parser.add_argument('--lambda_au', type=float, nargs='+', default=[0.0]*17, help='weight for 17 Action Units')
        self.parser.add_argument('--no_ganFeat_loss', action='store_true', help='if specified, do *not* use discriminator feature matching loss')
        self.parser.add_argument('--no_au_loss', action='store_true', help='if specified, do *not* use AU matching loss')        
        self.parser.add_argument('--gan_mode', type=str, default='hinge', help='(ls|original|hinge)')
        self.parser.add_argument('--pool_size', type=int, default=0, help='the size of image buffer that stores previously generated images')
        self.parser.add_argument('--times_G', type=int, default=1,
                                 help='time of training generator before traning discriminator')

        self.parser.add_argument('--crop_size', type=int, default=224, help='number of clusters for features')
        self.parser.add_argument("--Arc_path", type=str, default='arcface_model/arcface_checkpoint.tar', help="run ONNX model via TRT")
        self.parser.add_argument("--total_step", type=int, default=600, help='total training step')

        self.parser.add_argument("--video_path", type=str, default='../UT_data/HC-S37-E01.mp4 ', help="video path to swap")
        self.parser.add_argument("--output_path", type=str, default='./output/result.mp4', help=" path to save swapped video")
        self.parser.add_argument("--temp_path", type=str, default='./temp_results', help="path to save temporarily images")
        self.parser.add_argument('--AU_backbone', default='resnet50', type=str, choices=['resnet18', 'resnet50', 'resnet101',
                    'swin_transformer_tiny', 'swin_transformer_small', 'swin_transformer_base'], help="backbone architecture resnet / swin_transformer")
        self.parser.add_argument("--fixed_id_path", type=str, default='./id_imgs/ronaldo.jpg', help="path to fixed id image")
        self.parser.add_argument('--openface_bin', type=str, 
            default="/home/fatemeh/PD-face/OpenFace/build/bin/FeatureExtraction", help='path to save foder of openface')
        self.parser.add_argument('--root_video', type=str, 
            default='../UT_data_test_videos', help='path to root foder of test videos for video_evaluation')


        # for displays
        self.parser.add_argument('--use_tensorboard', type=str2bool, default='False')
        self.isTrain = True

    def parse(self, save=True):
        if not self.initialized:
            self.initialize()
        self.opt = self.parser.parse_args()
        self.opt.isTrain = self.isTrain   # train or test

        args = vars(self.opt)

        # print('------------ Options -------------')
        # for k, v in sorted(args.items()):
        #     print('%s: %s' % (str(k), str(v)))
        # print('-------------- End ----------------')

        # save to the disk
        if self.opt.isTrain:
            expr_dir = os.path.join(self.opt.checkpoints_dir, self.opt.expr_name)
            util.mkdirs(expr_dir)
            if save and self.opt.continue_train:
                file_name = os.path.join(expr_dir, 'opt.txt')
                with open(file_name, 'wt') as opt_file:
                    opt_file.write('------------ Options -------------\n')
                    for k, v in sorted(args.items()):
                        opt_file.write('%s: %s\n' % (str(k), str(v)))
                    opt_file.write('-------------- End ----------------\n')
        return self.opt


   