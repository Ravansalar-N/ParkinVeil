import os
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from models.models import create_model
from insightface_func.face_detect_crop_single import Face_detect_crop

import onnxruntime as ort
from options.train_options import TrainOptions
from tqdm import tqdm

ort.set_default_logger_severity(3)  # 0=VERBOSE, 1=INFO, 2=WARNING, 3=ERROR, 4=FATAL
def _totensor(array):
    tensor = torch.from_numpy(array)
    img = tensor.transpose(0, 1).transpose(0, 2).contiguous()
    return img.float().div(255)


def process_batch(frames, au_list, swap_model, latent_id=None, swap=False):
    # Convert the frame list to one tensor and move it to the GPU
    batch_tensor = torch.stack(frames).cuda() # Shape: (B, 3, H, W)  ; (0,1)
    

    with torch.no_grad():
        if swap:
            # Repeat latent_id for the batch
            latent_batch = latent_id.repeat(batch_tensor.size(0), 1)
            batch_tensor = (batch_tensor * 2.0) - 1.0   #(-1,1)
            batch_tensor = swap_model.netG(batch_tensor, latent_batch)   #(0,1)
        
        frame_for_AU = swap_model.spNorm(batch_tensor)
        au_vectors = swap_model.netAU(frame_for_AU)[:, :25]
        au_list.append(au_vectors.cpu().numpy())

        # batch_down = F.interpolate(batch_tensor, size=(112, 112))
        # batch_down = swap_model.spNorm(batch_down)
        # latent_out = swap_model.netArc(batch_down)
        # latent_out = F.normalize(latent_out, p=2, dim=1)

        # id_list.append(latent_out.cpu().numpy())

        

def video_AU(video_path, swap_model, detect_model, latent_id=None, batch_size=32, crop_size=224, swap=True):
    video = cv2.VideoCapture(video_path)
    au_list = []
    pending_frames = []

    while True:
        ret, frame = video.read()
        if not ret:
            break
            
        detect_results = detect_model.get(frame, crop_size)
        if detect_results is not None and len(detect_results[0]) > 0:
            # Preprocess the frame and convert it to a tensor
            frame_align_crop = detect_results[0][0]
            frame_tensor = _totensor(cv2.cvtColor(frame_align_crop, cv2.COLOR_BGR2RGB))
            pending_frames.append(frame_tensor)

        # Process on the GPU when the frame count reaches the batch size or the video ends
        if len(pending_frames) == batch_size:
            process_batch(pending_frames, au_list, swap_model, latent_id, swap)
            pending_frames = []

    # Process the remaining frames at the end of the video
    if len(pending_frames) > 0:
        process_batch(pending_frames, au_list, swap_model, latent_id, swap)

    video.release()
    return np.vstack(au_list) if au_list else np.empty((0, 25), dtype=np.float32)


def video_AU_feature(input_root, output_root, model, app, latent_id=None, swap=True):
    out_csv = os.path.join(output_root, 'test_features.csv')
    
    label_dict = {'HC': 0, 'PD': 1}

    rows = []
    subjects = [f for f in os.listdir(input_root) if not f.lower().endswith((".csv", ".npy"))]
    # print(subjects)
    for sbj in tqdm(subjects, desc='Extracting AU features'):
        sbj_path = os.path.join(input_root, sbj)
        # print(sbj_path)
        video_list = [f for f in os.listdir(sbj_path) if f.lower().endswith((".mp4"))]

        for video in video_list:
            video_name = os.path.splitext(video)[0]
            video_path = os.path.join(sbj_path, video)
            # print(video_path)
            out_npy = os.path.join(output_root, f'{video_name}.npy')
            # id_npy = os.path.join(output_root, f'{video_name}_id.npy')
            if not os.path.exists(out_npy):
                au_arr = video_AU(video_path,  model, app, latent_id=latent_id, swap=swap)
                np.save(out_npy, au_arr)
            else:
                au_arr = np.load(out_npy)
            # print(au_arr)
            # np.save(out_npy, au_arr)
            d = au_arr[7:, :] - au_arr[:-7, :]
            var = np.var(d, axis=0)  
            label = video_name.split('-')[0]
            row = {
                'name': video_name,
                'label': label_dict[label]
            }
            tqdm.write(f"processing {video_name} .")
            for i, v in enumerate(var):
                row[f'AU_var_{i}'] = float(v)

            rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"Saved {len(df)} rows to {out_csv}")

def extract_AU_features(opt):
    # opt = TrainOptions().parse()
    # root_dir='../UT_data/test'
    root_dir = opt.root_video
    id_path = './id_imgs/m5.png'
    model = create_model(opt)
    model.eval()

    app = Face_detect_crop(name="buffalo_l", root="./insightface_func/models")
    app.prepare(ctx_id=0, det_thresh=0.6, det_size=(256, 256), mode="None")


    # for root_dir in ['../UT_data/train', '../UT_data/test']:
    #     video_AU_feature(root_dir, root_dir, model, app, swap=False)


    # root_dir = '../UT_data/test'
    # id_path = './id_imgs/m5.png'
    img_id = cv2.imread(id_path)
    img_id_crop, _ = app.get(img_id, 224) 
    img_id_tensor = _totensor(cv2.cvtColor(img_id_crop[0], cv2.COLOR_BGR2RGB)).unsqueeze(0).cuda()
    latent_id = model.ID_latent(img_id_tensor)

    output_root = f'{opt.out_root}/{opt.run_name}'
    os.makedirs(output_root, exist_ok=True)
    video_AU_feature(root_dir, output_root, model, app, latent_id=latent_id, swap=opt.pd_analysis_for_swap)

def extract_and_save_aus(opt):
    # root_dir = opt.root_video
    root_dir = opt.out_root
    model = create_model(opt)
    model.eval()

    
    app = Face_detect_crop(name="buffalo_l", root="./insightface_func/models")
    app.prepare(ctx_id=0, det_thresh=0.6, det_size=(256, 256), mode="None")

    # folders = os.listdir(root_dir)
    # for folder in tqdm(folders):
    # folder_path = os.path.join(root_dir, folder)
    folder_path = os.path.join(root_dir, opt.run_name)
    video_list = [f for f in os.listdir(folder_path) if f.lower().endswith((".mp4"))]
    for video in tqdm(video_list, desc='Extracting OpenGraph AUs'):
        video_name = os.path.splitext(video)[0]
        video_path = os.path.join(folder_path, video)
        out_path = os.path.join(folder_path, f'{video_name}.npy')
        au_arr = video_AU(video_path,  model, app, swap=False)
        np.save(out_path, au_arr)



if __name__ == '__main__':
    opt         = TrainOptions().parse()
    os.makedirs(opt.out_root, exist_ok=True)
    extract_and_save_aus(opt)
    # extract_AU_features(opt)



        
        
