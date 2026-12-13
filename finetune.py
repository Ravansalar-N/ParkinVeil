#!/usr/bin/env python3
# -*- coding:utf-8 -*-
#############################################################
# File: train.py
# Created Date: Monday December 27th 2021
# Author: Chen Xuanhong
# Email: chenxuanhongzju@outlook.com
# Last Modified:  Friday, 22nd April 2022 10:49:26 am
# Modified By: Chen Xuanhong
# Copyright (c) 2021 Shanghai Jiao Tong University
#############################################################

import os
import cv2
import time
import random
import numpy as np
import json
import torch
from torch.backends import cudnn

from util import util
from util.plot import plot_batch

from models.models import create_model
# from data.data_loader_Swapping import GetLoader
from data.data_loader_swapping_folds import GetLoader

from torch.utils.data import DataLoader, Subset
from insightface_func.face_detect_crop_single import Face_detect_crop

from tqdm import tqdm
import mlflow
import onnxruntime as ort


# Reduce ONNX Runtime logging (hide warnings)
ort.set_default_logger_severity(3)  # 0=VERBOSE, 1=INFO, 2=WARNING, 3=ERROR, 4=FATAL


def _totensor(array):
    tensor = torch.from_numpy(array)
    img = tensor.transpose(0, 1).transpose(0, 2).contiguous()
    return img.float().div(255)


def Train(opt):
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("SimSwap_Experiment")
    with mlflow.start_run(run_name=opt.run_name):
       
        #sample_path = os.path.join(opt.checkpoints_dir, opt.expr_name, 'samples')
        sample_path = os.path.join('./output', 'eval_samples')
        if not os.path.exists(sample_path):
            os.makedirs(sample_path)

        log_path = os.path.join(opt.checkpoints_dir, opt.expr_name, 'summary')

        if not os.path.exists(log_path):
            os.makedirs(log_path)

        if opt.continue_train:
            start_epoch = opt.which_epoch  
        else:    
            start_epoch = 1

        print(f'start training from epoch {start_epoch}')
        
        os.environ['CUDA_VISIBLE_DEVICES'] = str(opt.gpu_ids)
        print("GPU used : ", str(opt.gpu_ids))

        cudnn.benchmark = True

        model = create_model(opt)
        app = Face_detect_crop(name="buffalo_l", root="./insightface_func/models")
        app.prepare(ctx_id=0, det_thresh=0.6, det_size=(256, 256), mode="None")

        #####################################################          
        log_name = os.path.join(log_path, 'loss_log.txt')

        with open(log_name, "a") as log_file:
            now = time.strftime("%c")
            log_file.write('================ Training Loss (%s) ================\n' % now)

        optimizer_G, optimizer_D = model.optimizer_G, model.optimizer_D

        import json


        with open("subject_splits.json", "r") as f:
            folds = json.load(f)

        current_fold = f"fold_{opt.fold}"  # for example, fold_1
        train_subjects = folds[current_fold]["train"]
        val_subjects   = folds[current_fold]["val"]


        train_loader = GetLoader(
            dataset_roots=opt.dataset,
            batch_size=opt.batchSize,
            dataloader_workers=8,
            random_seed=1234,
            allowed_subjects=train_subjects,
            shuffle=True,
            drop_last=True
        )

        test_loader = GetLoader(
            dataset_roots=opt.dataset,
            batch_size=opt.batchSize,
            dataloader_workers=8,
            random_seed=1234,
            allowed_subjects=val_subjects,
            shuffle=False,
            drop_last=False
        )

        # train_root = os.path.join(opt.dataset,'train')
        # train_loader    = GetLoader(train_root,opt.batchSize,8,1234)

        # test_root = os.path.join(opt.dataset,'test')
        # test_loader    = GetLoader(test_root,opt.batchSize,8,1234)

        randindex = [i for i in range(opt.batchSize)]
        random.shuffle(randindex)

        total_step  = opt.total_step
       
        from util.logo_class import logo_class
        logo_class.print_start_training()
        
        #prepair fixed id
        fixed_id_path = opt.fixed_id_path #'./demo_file/ronaldo.jpg' 
        fixed_id_whole = cv2.imread(fixed_id_path)
        fixed_id_align, _ = app.get(fixed_id_whole, 224) 
        fixed_id_tensor = _totensor(cv2.cvtColor(fixed_id_align[0], cv2.COLOR_BGR2RGB)).unsqueeze(0).cuda()
        fixed_latent_id = model.ID_latent(fixed_id_tensor)


        # Training Cycle
        for step in tqdm(range(start_epoch, total_step), desc='training'):
            if opt.pcgrad:
                lr = model.base_optimizer.param_groups[0]['lr']
            else:
                lr = model.optimizer_G.param_groups[0]['lr']

            mlflow.log_metric("LR", lr, step=step)
            for interval in range(opt.times_G + 1):
                random.shuffle(randindex)
                src_image1, src_image2, src_image3  = train_loader.next()
                
                if step%2 == 0:
                    img_id = src_image2
                else:
                    img_id = src_image2[randindex]

                img_id_for_arc = (img_id + 1) / 2 
                latent_id = model.ID_latent(img_id_for_arc)

                if interval%(opt.times_G + 1) == 0:
                    for p in model.netG.parameters():
                        p.requires_grad = False
                    for p in model.netD1.parameters():
                        p.requires_grad = True
                    for p in model.netD2.parameters():
                        p.requires_grad = True

                    model.netD1.train()
                    model.netD2.train()

                    loss_list_D, img_fake = model(img_id, src_image1, src_image3, latent_id, for_G=False)
                    
                    loss_D          = loss_list_D[1] + loss_list_D[2]
                    model.optimizer_D.zero_grad()
                    loss_D.backward()
                    model.optimizer_D.step()
                    model.scheduler_D.step()

                else:
                    for p in model.netG.parameters():
                        p.requires_grad = True
                    for p in model.netD1.parameters():
                        p.requires_grad = False
                    for p in model.netD2.parameters():
                        p.requires_grad = False

                    model.netG.train()

                    loss_list_G, loss_list_AU, img_fake = model(img_id, src_image1, src_image3, latent_id, for_G=True)
                    loss_G = sum(loss_list_G)

                    model.optimizer_G.zero_grad()    

                    if opt.pcgrad:
                        loss_G_pcgrad = [sum(loss_list_G[:4]),  sum(loss_list_G[4:])]
                        task_names = ['rest', 'au']
                        should_log = ((step + 1) % opt.log_frep == 0)
                        grad_metrics = model.optimizer_G.pc_backward(loss_G_pcgrad, task_names=task_names, compute_metrics=should_log)
                        if should_log:
                            for k, v in grad_metrics.items():
                                mlflow.log_metric(k, v, step=step)
                    else:
                        # loss_G      = sum(loss_list_G)
                        loss_G.backward()

                    model.optimizer_G.step()
                    model.scheduler_G.step()

            if (step + 1) % opt.eval_freq == 0:  
                model.netG.eval()
                model.netD1.eval()
                model.netD2.eval()
                
                with torch.no_grad():
                    src_image1_test, src_image2_test, src_image3_test = test_loader.next()

                    img_id_for_arc = (src_image2_test + 1) / 2 
                    latent_id_t  = model.ID_latent(img_id_for_arc)
                    
                    loss_list_G_t, loss_list_AU_t, _ = model(src_image2_test, src_image1_test, src_image3_test, latent_id_t, for_G=True, mode='train')
                    loss_list_D_t, _ = model(src_image2_test, src_image1_test, src_image3_test, latent_id_t, for_G=False, mode='train')
                    
                    loss_G_t = sum(loss_list_G_t)
                    loss_D_t = loss_list_D_t[1] + loss_list_D_t[2]
                    
                errors = {
                        "G_Loss/train":loss_G.item(),
                        "G_GAN/train":loss_list_G[0].item(),
                        "G_ID/train":loss_list_G[2].item(),
                        "G_Rec/train":loss_list_G[3].item(),
                        "G_feat/train":loss_list_G[1].item(),
                        "G_au/train":loss_list_G[4].item(),
                        "G_vel/train":loss_list_G[5].item(),
                        "G_corr/train":loss_list_G[6].item(),
                        # "G_eye/train":loss_list_G[7].item(),
                        "G_pau/train":loss_list_AU[0].item(),
                        "G_pvel/train":loss_list_AU[1].item(),
                        "G_pcorr/train":loss_list_AU[2].item(),
                        "D_fake/train":loss_list_D[2].item(),
                        "D_real/train":loss_list_D[1].item(),
                        "D_loss/train":loss_D.item(),
                        "G_Loss/test":loss_G_t.item(),
                        "G_GAN/test":loss_list_G_t[0].item(),
                        "G_ID/test":loss_list_G_t[2].item(),
                        "G_Rec/test":loss_list_G_t[3].item(),
                        "G_feat/test":loss_list_G_t[1].item(),
                        "G_au/test":loss_list_G_t[4].item(),
                        "G_vel/test":loss_list_G_t[5].item(),
                        "G_corr/test":loss_list_G_t[6].item(),
                        # "G_eye/test":loss_list_G_t[7].item(),
                        "G_pau/test":loss_list_AU_t[0].item(),
                        "G_pvel/test":loss_list_AU_t[1].item(),
                        "G_pcorr/test":loss_list_AU_t[2].item(),
                        "D_fake/test":loss_list_D_t[2].item(),
                        "D_real/test":loss_list_D_t[1].item(),
                        "D_loss/test":loss_D_t.item()
                    }
                mlflow.log_metrics(errors, step=step)
            
            # Print out log info and grad metrics
            if (step + 1) % opt.log_frep == 0:
                message = '( step: %d, ) ' % (step)
                for k, v in errors.items():
                    message += '%s: %.3f ' % (k, v)

                with open(log_name, "a") as log_file:
                    log_file.write('%s\n' % message)

                

            ### display output images
            if (step + 1) % opt.sample_freq == 0:
                model.eval()
                model.phase = 'test'
                with torch.no_grad():
                    imgs        = list()
                    zero_img    = (torch.zeros_like(src_image1_test[0,...]))
                    imgs.append(zero_img.cpu().numpy())
                    save_img = ((src_image1_test.cpu() + 1) / 2).numpy() #[0,1]

                    for r in range(opt.batchSize):
                        imgs.append(save_img[r,...])

                    img_id_for_arc = (src_image2_test + 1) / 2 
                    id_vector  = model.ID_latent(img_id_for_arc)
                    
                    for i in range(opt.batchSize):
                        imgs.append(save_img[i,...])
                        image_infer = src_image1_test[i, ...].repeat(opt.batchSize, 1, 1, 1)
                        img_fake  = model.netG.forward(image_infer, id_vector)  #[0,1]
                        img_fake = img_fake.cpu()
                        img_fake = torch.clamp(img_fake, 0, 1) 
                        img_fake    = img_fake.numpy()
                        for j in range(opt.batchSize):
                            imgs.append(img_fake[j,...])
                    print("Save test data")
                    imgs = np.stack(imgs, axis = 0).transpose(0,2,3,1)
                    plot_batch(imgs, os.path.join(sample_path, 'step_'+str(step+1)+'.jpg'))

                    # ==========================================
                    # Fixed ID Only Evaluation Image
                    # ==========================================

                    fixed_imgs = []
                    fixed_imgs.append(zero_img.cpu().numpy())

                    for r in range(opt.batchSize):
                        fixed_imgs.append(save_img[r])

                    fixed_id_repeat = fixed_latent_id.repeat(opt.batchSize, 1)

                    # inference
                    img_fake = model.netG.forward(src_image1_test, fixed_id_repeat)
                    img_fake = img_fake.cpu()
                    img_fake = torch.clamp(img_fake, 0, 1)
                    img_fake = img_fake.numpy()

                    fixed_id_display = fixed_id_tensor[0].detach().cpu().numpy() 
                    fixed_imgs.append(fixed_id_display)

                    for j in range(opt.batchSize):
                        fixed_imgs.append(img_fake[j])

                    fixed_imgs = np.stack(fixed_imgs, axis=0).transpose(0,2,3,1)

                    plot_batch(
                        fixed_imgs,
                        os.path.join(sample_path, 'fixed_id_step_'+str(step+1)+'.jpg'),
                        rows=2,
                        cols=opt.batchSize + 1
                    )

                    print("Saved fixed ID evaluation image")

                model.phase = 'train'
            

            ### save latest model
            if (step+1) % opt.model_freq==0:
                print('saving the latest model (steps %d)' % (step+1))
                model.save(step+1)            
           
       
