import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from torch.autograd import Variable
from .base_model import BaseModel
from . import networks
import subprocess # Maybe used for external scripts
import shutil # For file operations
# --- ADD THIS LINE ---
import tempfile
from PIL import Image
import pandas as pd
from torch.optim import lr_scheduler
from .pcgrad import PCGrad

# from .OpenGraphAU_models.ANFL import MEFARG     #stage1 
from .OpenGraphAU_models.MEFL import MEFARG         #stage2
from collections import OrderedDict
# from OpenGraphAU_models.resnet import resnet18, resnet50, resnet101
# from OpenGraphAU_models.graph import normalize_digraph
# from OpenGraphAU_models.basic_block import *

class DifferentiableAU(nn.Module):
    def __init__(self, device='cuda'):
        super(DifferentiableAU, self).__init__()
        self.device = device
        
        # Load the ResMaskNet model used by Py-Feat
        # This model outputs 17 AUs
        self.model = ResMaskNet()
        
        # Load the default weights (usually downloaded on the first py-feat run)
        # Find the weights path in the py-feat resources
        weight_path = get_resource_path("resmasknet_multi_label_state_dict.pth")
        state_dict = torch.load(weight_path, map_location=device)
        self.model.load_state_dict(state_dict)
        
        self.model.to(device)
        self.model.eval() # Set evaluation mode
        
        # Freeze all parameters to prevent training this model
        for param in self.model.parameters():
            param.requires_grad = False
        
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(self.device)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(self.device)

    def forward(self, x):
        """
        x: [B, 3, 224, 224] Tensor in the range [-1, 1]
        """
        # 1. Convert the range from [-1, 1] to [0, 1] for the model
        x = (x + 1.0) / 2.0

        x = (x - self.mean) / self.std
        
        au_output = self.model(x)
        
        return au_output



class SpecificNorm(nn.Module):
    def __init__(self, epsilon=1e-8):
        """
            @notice: avoid in-place ops.
            https://discuss.pytorch.org/t/encounter-the-runtimeerror-one-of-the-variables-needed-for-gradient-computation-has-been-modified-by-an-inplace-operation/836/3
        """
        super(SpecificNorm, self).__init__()
        self.mean = np.array([0.485, 0.456, 0.406])
        self.mean = torch.from_numpy(self.mean).float().cuda()
        self.mean = self.mean.view([1, 3, 1, 1])

        self.std = np.array([0.229, 0.224, 0.225])
        self.std = torch.from_numpy(self.std).float().cuda()
        self.std = self.std.view([1, 3, 1, 1])

    def forward(self, x):
        mean = self.mean.expand([1, 3, x.shape[2], x.shape[3]])
        std = self.std.expand([1, 3, x.shape[2], x.shape[3]])

        x = (x - mean) / std

        return x

class fsModel(BaseModel):
    def name(self):
        return 'fsModel'

    def initialize(self, opt):
        BaseModel.initialize(self, opt)
        if opt.resize_or_crop != 'none' or not opt.isTrain:  # when training at full res this causes OOM
            torch.backends.cudnn.benchmark = True
        self.isTrain = opt.isTrain
        self.phase = opt.phase

        device = torch.device("cuda:0")

        if opt.crop_size == 224:
            from .fs_networks import Generator_Adain_Upsample, Discriminator
        elif opt.crop_size == 512:
            from .fs_networks_512 import Generator_Adain_Upsample, Discriminator

        # Generator network
        self.netG = Generator_Adain_Upsample(input_nc=3, output_nc=3, latent_size=512, n_blocks=9, deep=False)
        self.netG.to(device)

        # Id networ
        netArc_checkpoint = opt.Arc_path
        #print(netArc_checkpoint)
        netArc_checkpoint = torch.load(netArc_checkpoint, map_location=torch.device("cpu"), weights_only=False)
        self.netArc = netArc_checkpoint
        self.netArc = self.netArc.to(device)
        self.netArc.eval()

        # Discriminator network
        if opt.gan_mode == 'original':
            use_sigmoid = True
        else:
            use_sigmoid = False
        self.netD1 = Discriminator(input_nc=3, use_sigmoid=use_sigmoid)
        self.netD2 = Discriminator(input_nc=3, use_sigmoid=use_sigmoid)
        self.netD1.to(device)
        self.netD2.to(device)

        # self.netAU = MEFARG(num_main_classes=27, num_sub_classes=14, backbone=opt.AU_backbone, neighbor_num=4, metric='dots')
        # self.netAU = self.load_state_dict(self.netAU, 
        #     './OpenGraphAU_ckp/OpenGprahAU-ResNet50_first_stage.pth') 
        self.netAU = MEFARG(num_main_classes=27, num_sub_classes=14, backbone=opt.AU_backbone)

        self.netAU = self.load_state_dict(self.netAU, 
            './OpenGraphAU_ckp/OpenGprahAU-ResNet50_second_stage.pth') 
        self.netAU = self.netAU.to(device)
        self.netAU.eval()

        self.numAU = 25
        self.lambda_au = [0.0] * self.numAU
        if opt.load_lambda_au:
            loaded = np.load(opt.lambda_au_path)
            self.lambda_au = torch.tensor(loaded, dtype=torch.float32, device=device)
        elif len(self.opt.lambda_au_values):
            for idx, val in zip(self.opt.lambda_au_indices, self.opt.lambda_au_values):
                self.lambda_au[idx] = val
            self.lambda_au = torch.tensor(self.lambda_au, dtype=torch.float32, device=device)
        else:
            self.lambda_au = torch.tensor(self.lambda_au, dtype=torch.float32, device=device)
        
        self.au_threshold = self.opt.au_threshold
        # Model E colour loss: BiSeNet parsing of the real frame gives the skin/hair masks
        self.use_color = getattr(opt, 'lambda_color_skin', 0) > 0 or getattr(opt, 'lambda_color_hair', 0) > 0
        if self.use_color:
            import json, kornia
            from parsing_model.model import BiSeNet
            self.rgb_to_lab = kornia.color.rgb_to_lab
            self.netParse = BiSeNet(n_classes=19)
            self.netParse.load_state_dict(torch.load('./parsing_model/checkpoint/79999_iter.pth', map_location='cpu'))
            self.netParse = self.netParse.to(device).eval()
            for p in self.netParse.parameters():
                p.requires_grad_(False)
            ref = json.load(open(opt.color_ref_stats))
            self.ref_skin_ab = torch.tensor(ref['skin_ab'], dtype=torch.float32, device=device)
            self.ref_hair_lab = torch.tensor(ref['hair_lab'], dtype=torch.float32, device=device)
        self.color_weight = 0.0   # set per step by finetune.py: 1 on cross-identity steps
        self.loss_color_parts = (0.0, 0.0)
        #
        self.spNorm =SpecificNorm()
        self.downsample = nn.AvgPool2d(3, stride=2, padding=[1, 1], count_include_pad=False)
        self.pipe = None
        if getattr(opt, 'train_pipeline', False):
            from .e_pipeline import EPipeline
            self.pipe = EPipeline(self.spNorm, device, parts=opt.pipeline_parts, keep=getattr(opt, 'pipeline_keep', 'full'))

        # load networks
        if opt.continue_train or opt.phase=='test' or opt.phase == 'conf':  # or opt.load_pretrain:
            pretrained_path =  opt.load_pretrain
        else:
            pretrained_path = 'checkpoints/people' #if self.isTrain else opt.load_pretrain
        
        print (pretrained_path)
        self.load_network(self.netG, 'G', opt.which_epoch, pretrained_path)
        self.load_network(self.netD1, 'D1', opt.which_epoch, pretrained_path)
        self.load_network(self.netD2, 'D2', opt.which_epoch, pretrained_path)


        if self.isTrain:
            # define loss functions
            # self.loss_filter = self.init_loss_filter(not opt.no_ganFeat_loss, not opt.no_au_loss)

            self.criterionGAN = networks.GANLoss(opt.gan_mode, tensor=self.Tensor, opt=self.opt)
            self.criterionFeat = nn.L1Loss()
            self.criterionRec = nn.L1Loss()
            # self.criterionAU = nn.MSELoss()

           # initialize optimizers

            # optimizer G
            params = list(self.netG.parameters())
            if opt.pcgrad:
                self.base_optimizer = torch.optim.Adam(params, lr=opt.lr, betas=(opt.beta1, 0.999))

                self.optimizer_G = PCGrad(self.base_optimizer)
                self.scheduler_G = lr_scheduler.StepLR(self.base_optimizer, step_size=opt.niter_decay, gamma=0.1)
            else:
                self.optimizer_G = torch.optim.Adam(params, lr=opt.lr, betas=(opt.beta1, 0.999))   
                # self.scheduler_G = lr_scheduler.StepLR(self.optimizer_G, step_size=opt.niter_decay, gamma=0.1)
                self.scheduler_G = lr_scheduler.CosineAnnealingLR(self.optimizer_G, T_max=opt.total_step, eta_min=1e-6)


            # optimizer D
            params = list(self.netD1.parameters()) + list(self.netD2.parameters())
            self.optimizer_D = torch.optim.Adam(params, lr=opt.lr*0.1, betas=(opt.beta1, 0.999))
            # self.scheduler_D = lr_scheduler.StepLR(self.optimizer_D, step_size=opt.niter_decay, gamma=0.1)
            self.scheduler_D = lr_scheduler.CosineAnnealingLR(self.optimizer_D, T_max=opt.total_step, eta_min=1e-6)


    def load_state_dict(self, model, path):
        checkpoints = torch.load(path,map_location=torch.device('cpu'), weights_only=False)
        state_dict = checkpoints['state_dict']
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            if 'module.' in k:
                k = k[7:]  # remove `module.`
            new_state_dict[k] = v
        # load params
        model.load_state_dict(new_state_dict,strict=False)
        return model


    def _gradinet_penalty_D(self, netD, img_att, img_fake):
        # interpolate sample
        bs = img_fake.shape[0]
        alpha = torch.rand(bs, 1, 1, 1).expand_as(img_fake).cuda()
        interpolated = Variable(alpha * img_att + (1 - alpha) * img_fake, requires_grad=True)
        pred_interpolated = netD.forward(interpolated)
        pred_interpolated = pred_interpolated[-1]

        # compute gradients
        grad = torch.autograd.grad(outputs=pred_interpolated,
                                   inputs=interpolated,
                                   grad_outputs=torch.ones(pred_interpolated.size()).cuda(),
                                   retain_graph=True,
                                   create_graph=True,
                                   only_inputs=True)[0]

        # penalize gradients
        grad = grad.view(grad.size(0), -1)
        grad_l2norm = torch.sqrt(torch.sum(grad ** 2, dim=1))
        loss_d_gp = torch.mean((grad_l2norm - 1) ** 2)

        return loss_d_gp

    def cosin_metric(self, x1, x2):
        #return np.dot(x1, x2) / (np.linalg.norm(x1) * np.linalg.norm(x2))
        return torch.sum(x1 * x2, dim=1) / (torch.norm(x1, dim=1) * torch.norm(x2, dim=1))
    
    def temporal_loss(self, pred_au_t, pred_au_next, true_au_t, true_au_next):
        """
        pred_au_t, pred_au_next: OpenGraphAU outputs for swapped frames at times t and t+7 -> shape: (B, num_aus)
        true_au_t, true_au_next: Target/real AUs at times t and t+7 -> shape: (B, num_aus)
        """
        # Temporal dynamics (changes in facial muscle movement between consecutive frames)
        delta_true = true_au_next - true_au_t
        delta_pred = pred_au_next - pred_au_t

        # 1. Temporal change magnitude error (Temporal Velocity Loss)
        diff_vel = F.smooth_l1_loss(delta_pred, delta_true, beta=0.05, reduction='none')
        loss_vel = diff_vel.mean(dim=0)

        # 2. Pearson correlation between the two change vectors (Pearson Correlation Loss)
        # Center around the mean along the frame or feature dimension
        d_p = delta_pred - delta_pred.mean(dim=0, keepdim=True)
        d_t = delta_true - delta_true.mean(dim=0, keepdim=True)

        norm_p = torch.norm(d_p, p=2, dim=0)
        norm_t = torch.norm(d_t, p=2, dim=0)

        cosine_sim = (d_p * d_t).sum(dim=0) / (norm_p * norm_t + 1e-8)  # shape: (num_aus,)
        cosine_sim = torch.clamp(cosine_sim, -1.0, 1.0)
        # Correlation ranges from -1 to +1; the inverse loss (1 - r) ranges from 0 to 2
        loss_corr = 1.0 - cosine_sim  # shape: (num_aus,)
        
        return loss_vel , loss_corr

    def ID_latent(self, img_id):
        # img_id: tensor, [0,1]
        img_id_112      = F.interpolate(img_id,size=(112,112))#, mode='bicubic'
        img_id_112      = self.spNorm(img_id_112)
        latent_id       = self.netArc(img_id_112)
        return F.normalize(latent_id, p=2, dim=1)

    rec_weight = 1.0   # set per step by finetune.py (--rec_same_only)

    def G_in(self, x):
        """x in [-1,1] -> the range netG expects (--input_range)."""
        return (x + 1) / 2 if getattr(self.opt, 'input_range', 'pm1') == '01' else x

    def sequence_loss(self, seq, latent_id):
        """seq: (S,T,3,H,W) in [-1,1], one video per row; latent_id: (S,512).
        netG runs with eval-mode BatchNorm so correlated frames do not change its running statistics."""
        S, T = seq.shape[:2]
        x = seq.flatten(0, 1)
        was_training = self.netG.training
        self.netG.eval()
        fake = self.netG(self.G_in(x), latent_id.repeat_interleave(T, 0))
        self.netG.train(was_training)
        with torch.no_grad():
            r = self.netAU(self.spNorm((x + 1) / 2))[:, :self.numAU].view(S, T, -1)
        f = self.netAU(self.spNorm(fake))[:, :self.numAU].view(S, T, -1)
        rc, fc = r - r.mean(1, keepdim=True), f - f.mean(1, keepdim=True)
        w = self.lambda_au / (self.lambda_au.sum() + 1e-8)
        dyn = F.smooth_l1_loss(fc, rc, beta=0.05, reduction='none').mean((0, 1)) * self.opt.au_scale
        # temporal correlation, only where the real AU moves
        sd_r, sd_f = (rc.pow(2).mean(1) + 1e-6).sqrt(), (fc.pow(2).mean(1) + 1e-6).sqrt()
        corr = (rc * fc).mean(1) / (sd_r * sd_f)
        gate = (sd_r / (sd_r + 0.05)).detach() * w
        c = ((1 - corr) * gate).sum() / (gate.sum() + 1e-8)
        return (dyn * w).sum(), c

    def color_loss(self, img_fake, img_att):
        """img_fake, img_att in [0,1]. Masked Lab means of the fake vs the reference identity, /10 so ~1 per 10 Lab units."""
        with torch.no_grad():
            x = F.interpolate(self.spNorm(img_att), size=(512, 512), mode='bilinear', align_corners=False)
            y = self.netParse(x)[0]
            lbl = F.interpolate(y, size=img_att.shape[-2:], mode='bilinear', align_corners=False).argmax(1)
            skin = sum((lbl == c) for c in (1, 7, 8, 10, 14)).float()[:, None]
            hair = (lbl == 17).float()[:, None]
        lab = self.rgb_to_lab(img_fake.clamp(0, 1))
        mmean = lambda M: (lab * M).sum((2, 3)) / (M.sum((2, 3)) + 1e-6)
        ok_s, ok_h = (skin.sum((1, 2, 3)) > 500).float(), (hair.sum((1, 2, 3)) > 300).float()
        ls = (mmean(skin)[:, 1:] - self.ref_skin_ab).abs().mean(1) / 10
        lh = (mmean(hair) - self.ref_hair_lab).abs().mean(1) / 10
        ls = (ls * ok_s).sum() / (ok_s.sum() + 1e-6)
        lh = (lh * ok_h).sum() / (ok_h.sum() + 1e-6)
        return ls, lh

    def forward(self, img_id, img_att, img_att_next, latent_id, for_G=True, mode='train'):
        loss_D_fake, loss_D_real, loss_D_GP = 0, 0, 0
        loss_G_GAN, loss_G_GAN_Feat, loss_G_AU, loss_G_ID, loss_G_Rec, loss_G_vel, loss_G_corr = 0,0,0,0,0,0,0
        # loss_G_eye = 0.0  # <--- Define the eye loss variable
        
        # img_att:(-1,1),   img_fake:(0,1)
        img_fake = self.netG.forward(self.G_in(img_att), latent_id)
        img_att = (img_att + 1)/2  #(0,1)
        img_fake_pre = img_fake
        if self.pipe is not None and mode == 'train':
            # Model E v2: losses on the inference-time image; rec loss uses the keep-composite before recolouring
            img_fake, img_fake_pre = self.pipe(img_fake, img_att, (img_id + 1) / 2)
        if img_att_next is not None:
            img_fake_next = self.netG.forward(self.G_in(img_att_next), latent_id)  
            img_att_next = (img_att_next + 1)/2  #(0,1)

        img_fake_downsample = self.downsample(img_fake)
        img_att_downsample = self.downsample(img_att)
        
        # ==================== Extract patches for both eye regions ====================
        # H, W = img_fake.shape[2], img_fake.shape[3]
        # y1, y2 = int(0.32 * H), int(0.55 * H)
        # x1, x2 = int(0.15 * W), int(0.85 * W)
        
        # eye_fake = img_fake[:, :, y1:y2, x1:x2]
        # eye_real = img_att[:, :, y1:y2, x1:x2]
        # ==================================================================
        
        if mode == 'train':
            if not for_G:
                # D_Fake
                fea1_fake = self.netD1.forward(img_fake.detach())
                fea2_fake = self.netD2.forward(img_fake_downsample.detach())
                pred_fake = [fea1_fake, fea2_fake]
                loss_D_fake = self.criterionGAN(pred_fake, False, for_discriminator=True)

                # D_real
                fea1_real = self.netD1.forward(img_att)
                fea2_real = self.netD2.forward(img_att_downsample)
                pred_real = [fea1_real, fea2_real]
                loss_D_real = self.criterionGAN(pred_real, True, for_discriminator=True)

                loss_D_GP = 0
                return [loss_D_GP, loss_D_real, loss_D_fake], img_fake

            else:
                # G_GAN
                fea1_fake = self.netD1.forward(img_fake)
                fea2_fake = self.netD2.forward(img_fake_downsample)
                pred_fake = [fea1_fake, fea2_fake]
                fea_fake = [fea1_fake, fea2_fake]
                loss_G_GAN = self.criterionGAN(pred_fake, True, for_discriminator=False)

                # GAN feature matching loss
                fea1_real = self.netD1.forward(img_att)
                fea2_real = self.netD2.forward(img_att_downsample)
                pred_real = [fea1_real, fea2_real]
                fea_real = [fea1_real, fea2_real]
                n_layers_D = 4
                num_D = 2
                if not self.opt.no_ganFeat_loss:
                    feat_weights = 4.0 / (n_layers_D + 1)
                    D_weights = 1.0 / num_D
                    for i in range(num_D):
                        for j in range(0, len(fea_fake[i]) - 1):
                            loss_G_GAN_Feat += D_weights * feat_weights * \
                                            self.criterionFeat(fea_fake[i][j],
                                                                fea_real[i][j].detach()) * self.opt.lambda_feat

                # G_ID
                img_fake_down = F.interpolate(img_fake, size=(112,112))
                img_fake_down = self.spNorm(img_fake_down)
                latent_fake = self.netArc(img_fake_down)
                loss_G_ID = (1 - torch.mean(self.cosin_metric(latent_fake, latent_id))) * self.opt.lambda_id

                # G_Rec
                loss_G_Rec = self.criterionRec(img_fake_pre, img_att) * self.opt.lambda_rec * self.rec_weight

                # ==================== Eye Patch Loss ====================
                
                # loss_G_eye = F.l1_loss(eye_fake, eye_real) * self.opt.lambda_eye
                # ========================================================

                # G_AU
                img_att_forAU = self.spNorm(img_att)
                img_att_next_forAU = self.spNorm(img_att_next)
                img_fake_forAU = self.spNorm(img_fake)
                img_fake_next_forAU = self.spNorm(img_fake_next)
                with torch.no_grad():
                    au_real = self.netAU(img_att_forAU)[:, :self.numAU].detach()
                    au_real_next = self.netAU(img_att_next_forAU)[:, :self.numAU].detach()
                au_fake = self.netAU(img_fake_forAU)[:, :self.numAU]
                au_fake_next = self.netAU(img_fake_next_forAU)[:, :self.numAU]
                loss_vel, loss_corr = self.temporal_loss(au_fake, au_fake_next, au_real, au_real_next)

                # 1. au
                delta_au = au_fake - au_real
                per_au_loss = F.smooth_l1_loss(delta_au, torch.zeros_like(delta_au), beta=0.05, reduction='none')
                per_au_loss = self.opt.au_scale * per_au_loss.mean(dim=0) 
                weighted_au_loss = per_au_loss * self.lambda_au
                # AU loss before lambda_au_factor; used for the grad-cosine diagnostic (defined even when factor = 0)
                self.loss_au_raw = weighted_au_loss.sum() / (self.lambda_au.sum() + 1e-8)
                loss_G_AU = (self.opt.lambda_au_factor) * self.opt.au_level_weight * self.loss_au_raw

                # 2. velocity of au
                loss_vel = self.opt.au_scale * loss_vel
                weighted_loss_vel = self.lambda_au * loss_vel
                loss_G_vel = (self.opt.lambda_vel_factor) * weighted_loss_vel.sum() / (self.lambda_au.sum() + 1e-8)

                # 3. correlation of au velocities
                weighted_loss_corr = self.lambda_au * loss_corr
                loss_G_corr = (self.opt.lambda_corr_factor) * weighted_loss_corr.sum() / (self.lambda_au.sum() + 1e-8)

                # Model E colour loss (raw parts kept for logging even on same-identity steps)
                loss_G_color = torch.zeros((), device=img_fake.device)
                if self.use_color:
                    ls, lh = self.color_loss(img_fake, img_att)
                    self.loss_color_parts = (float(ls), float(lh))
                    loss_G_color = self.color_weight * (self.opt.lambda_color_skin * ls + self.opt.lambda_color_hair * lh)

                # Add loss_G_eye to the returned loss list
                return [loss_G_GAN[0], loss_G_GAN_Feat, loss_G_ID, loss_G_Rec, loss_G_AU, loss_G_vel, loss_G_corr, loss_G_color], \
                       [per_au_loss.mean(), loss_vel.mean(), loss_corr.mean()], img_fake

        elif mode == 'test':
            # 1. ID Loss
            img_fake_down = F.interpolate(img_fake, size=(112, 112))
            img_fake_down = self.spNorm(img_fake_down)
            latent_fake = self.netArc(img_fake_down)
            latent_fake = F.normalize(latent_fake, p=2, dim=1)
            loss_G_ID = (1 - torch.mean(self.cosin_metric(latent_fake, latent_id)))


            # deid score
            img_att_down = F.interpolate(img_att, size=(112, 112))
            img_att_down = self.spNorm(img_att_down)
            latent_att = self.netArc(img_att_down)
            latent_att = F.normalize(latent_att, p=2, dim=1)
            # ID_sim = torch.mean(self.cosin_metric(latent_fake, latent_att))

            # 2. AU Loss
            img_att_forAU = self.spNorm(img_att)
            img_fake_forAU = self.spNorm(img_fake)
            au_real = self.netAU(img_att_forAU)[:, :self.numAU]
            au_fake = self.netAU(img_fake_forAU)[:, :self.numAU]

            delta_au = au_fake - au_real
            per_au_loss = F.smooth_l1_loss(delta_au, torch.zeros_like(delta_au), beta=0.05, reduction='none')
            per_au_loss = self.opt.au_scale * per_au_loss.mean(dim=0)  
            weighted_au_loss = per_au_loss * self.lambda_au
            loss_G_AU = self.opt.lambda_au_factor * weighted_au_loss.sum() / (self.lambda_au.sum() + 1e-8)
            
            loss_vel, loss_corr = torch.zeros_like(per_au_loss), torch.zeros_like(per_au_loss)
            if img_att_next is not None:
                img_att_next_forAU = self.spNorm(img_att_next)
                img_fake_next_forAU = self.spNorm(img_fake_next)
                au_real_next = self.netAU(img_att_next_forAU)[:, :self.numAU]
                au_fake_next = self.netAU(img_fake_next_forAU)[:, :self.numAU]
                loss_vel, loss_corr = self.temporal_loss(au_fake, au_fake_next, au_real, au_real_next)

                loss_vel = self.opt.au_scale * loss_vel
                weighted_loss_vel = self.lambda_au * loss_vel
                loss_G_vel = (self.opt.lambda_vel_factor) * weighted_loss_vel.sum() / (self.lambda_au.sum() + 1e-8)

                weighted_loss_corr = self.lambda_au * loss_corr
                loss_G_corr = (self.opt.lambda_corr_factor) * weighted_loss_corr.sum() / (self.lambda_au.sum() + 1e-8)

            # 3. feature matching loss
            fea1_fake = self.netD1.forward(img_fake)
            fea2_fake = self.netD2.forward(img_fake_downsample)
            fea_fake = [fea1_fake, fea2_fake]
            fea1_real = self.netD1.forward(img_att)
            fea2_real = self.netD2.forward(img_att_downsample)
            pred_real = [fea1_real, fea2_real]
            fea_real = [fea1_real, fea2_real]
            loss_G_GAN_Feat = 0.0
            n_layers_D = 4
            num_D = 2
            if not self.opt.no_ganFeat_loss:
                feat_weights = 4.0 / (n_layers_D + 1)
                D_weights = 1.0 / num_D
                for i in range(num_D):
                    for j in range(0, len(fea_fake[i]) - 1):
                        loss_G_GAN_Feat += D_weights * feat_weights * \
                                        self.criterionFeat(fea_fake[i][j], fea_real[i][j].detach())

            # 4. G_Rec & Eye Loss
            loss_G_Rec = self.criterionRec(img_fake, img_att)
            # loss_G_eye = F.l1_loss(eye_fake, eye_real)

            # 5. au binary agreement
            au_real_bin = (au_real >= self.au_threshold).float()
            au_fake_bin = (au_fake >= self.au_threshold).float()
            pau_agreement = (au_real_bin == au_fake_bin).float().mean(dim=0)    

            eval_results = {
                "loss_id": loss_G_ID,
                "loss_au": loss_G_AU,
                "per_au_loss": per_au_loss.detach().cpu().numpy(),
                "loss_feat": loss_G_GAN_Feat,
                "loss_rec": loss_G_Rec,
                # "loss_eye": loss_G_eye.detach().cpu().numpy(),
                "pau_agreement": pau_agreement.detach().cpu().numpy(),
                "pau_vel": loss_vel.detach().cpu().numpy(),
                "pau_corr": loss_corr.detach().cpu().numpy(),
                "pau_fake": au_fake.detach().cpu().numpy(),
                "pau_real": au_real.detach().cpu().numpy(),
                "id_fake":latent_fake.detach.cpu().numpy(),
                "id_real":latent_att.detach.cpu().numpy()
            }
            return eval_results, img_fake


    def save(self, which_epoch):
        self.save_network(self.netG, 'G', which_epoch, self.gpu_ids)
        self.save_network(self.netD1, 'D1', which_epoch, self.gpu_ids)
        self.save_network(self.netD2, 'D2', which_epoch, self.gpu_ids)
        '''if self.gen_features:
            self.save_network(self.netE, 'E', which_epoch, self.gpu_ids)'''

    def update_fixed_params(self):
        # after fixing the global generator for a number of iterations, also start finetuning it
        params = list(self.netG.parameters())
        if self.gen_features:
            params += list(self.netE.parameters())
        self.optimizer_G = torch.optim.Adam(params, lr=self.opt.lr, betas=(self.opt.beta1, 0.999))
        if self.opt.verbose:
            print('------------ Now also finetuning global generator -----------')

    def update_learning_rate(self):
        lrd = self.opt.lr / self.opt.niter_decay
        lr = self.old_lr - lrd
        for param_group in self.optimizer_D.param_groups:
            param_group['lr'] = lr
        for param_group in self.optimizer_G.param_groups:
            param_group['lr'] = lr
        if self.opt.verbose:
            print('update learning rate: %f -> %f' % (self.old_lr, lr))
        self.old_lr = lr


