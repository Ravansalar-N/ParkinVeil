import os
import json
import cv2
import random
import numpy as np
from PIL import Image
import re
import torch
import torch.nn.functional as F

from util import util
from util.add_watermark import watermark_image

# from models.projected_model import fsModel
from models.models import create_model
from parsing_model.model import BiSeNet

from insightface_func.face_detect_crop_single import Face_detect_crop
from util.reverse2original import reverse2wholeimage

import onnxruntime as ort
import matplotlib.pyplot as plt
from tqdm import tqdm

# Reduce ONNX Runtime logging (hide warnings)
ort.set_default_logger_severity(3)  # 0=VERBOSE, 1=INFO, 2=WARNING, 3=ERROR, 4=FATAL
def _totensor(array):
    tensor = torch.from_numpy(array)
    img = tensor.transpose(0, 1).transpose(0, 2).contiguous()
    return img.float().div(255)

def create_subject_grid(id1_path, id2_path, sources, swaps, save_path):

    size = 256

    id1_img = Image.open(id1_path).resize((size, size))
    id2_img = Image.open(id2_path).resize((size, size))

    src_imgs = [Image.open(p).resize((size, size)) for p in sources]
    swap_imgs = [Image.open(p).resize((size, size)) for p in swaps]

    grid = Image.new("RGB", (4*size, 3*size), (255,255,255))

    # row 0 : sources
    for i in range(3):
        grid.paste(src_imgs[i], ((i+1)*size, 0))

    # row 1 : id1 + swaps 1..3
    grid.paste(id1_img, (0, size))
    for i in range(3):
        grid.paste(swap_imgs[i], ((i+1)*size, size))

    # row 2 : id2 + swaps 4..6
    grid.paste(id2_img, (0, 2*size))
    for i in range(3):
        grid.paste(swap_imgs[i+3], ((i+1)*size, 2*size))

    grid.save(save_path)

def create_id_grid(subject_path, ids, swaps, save_path):

    size = 256

    id_imgs = [Image.open(p).resize((size, size)) for p in ids]

    src_img = Image.open(subject_path).resize((size, size))
    swap_imgs = [Image.open(p).resize((size, size)) for p in swaps]

    grid = Image.new("RGB", (13*size, 2*size), (255,255,255))

    # row 0 : sources
    for i in range(12):
        grid.paste(id_imgs[i], ((i+1)*size, 0))

    # row 1 : id1 + swaps 1..3
    grid.paste(src_img, (0, size))
    for i in range(12):
        grid.paste(swap_imgs[i], ((i+1)*size, size))


    grid.save(save_path)

def scalar_stats(x):
    arr = np.array(x, dtype=np.float32)
    return float(np.mean(arr)), float(np.std(arr)/4)

def vector_stats(x):
    """
    x shape:
    [
      [17 values],
      [17 values],
      ...
    ]
    """
    arr = np.array(x, dtype=np.float32)   # shape: [num_subjects, 17]
    avg = np.mean(arr, axis=0)
    sd  = np.std(arr, axis=0)/4
    return avg.tolist(), sd.tolist()
       
def Test(model, detect_app, parsing_net, latent_id, pic_b,pic_c, output_path, no_simswaplogo=True):
    #pic_a: id
    #pic_b: source
    #pic_c: support source for temporal losses

    torch.nn.Module.dump_patches = True

    logoclass = watermark_image('./simswaplogo/simswaplogo.png')
    crop_size = 224

    with torch.no_grad():

        img_b_whole = cv2.imread(pic_b)
        img_b_align_crop_list, b_mat_list = detect_app.get(img_b_whole,crop_size)

        img_c_whole = cv2.imread(pic_c)
        img_c_align_crop_list, c_mat_list = detect_app.get(img_c_whole,crop_size)

        swap_result_list = []
        b_align_crop_tenor_list = []
        loss_list = []

        for b_align_crop in img_b_align_crop_list:

            b_align_crop_tenor = _totensor(cv2.cvtColor(b_align_crop,cv2.COLOR_BGR2RGB))[None,...].cuda()
            b_align_crop_tenor_for_model = (b_align_crop_tenor * 2) - 1

            c_align_crop_tenor = _totensor(cv2.cvtColor(img_c_align_crop_list[0],cv2.COLOR_BGR2RGB))[None,...].cuda()
            c_align_crop_tenor_for_model = (c_align_crop_tenor * 2) - 1

            loss, swap_result = model(None, b_align_crop_tenor_for_model, \
                c_align_crop_tenor_for_model, latent_id, True, mode='test')

            loss_list.append(loss)
            swap_result_list.append(swap_result[0])
            b_align_crop_tenor_list.append(b_align_crop_tenor)


        reverse2wholeimage(b_align_crop_tenor_list, swap_result_list, b_mat_list, crop_size, img_b_whole, logoclass, \
            output_path, no_simswaplogo, pasring_model=parsing_net, use_mask=True, norm = model.spNorm)

        return loss


def Eval(opt):
    model = create_model(opt)
    model.eval()

    app = Face_detect_crop(name="buffalo_l", root="./insightface_func/models")
    app.prepare(ctx_id=0, det_thresh=0.6, det_size=(256, 256), mode="None")

    parseNet = BiSeNet(n_classes=19)
    parseNet.cuda()
    save_pth = os.path.join('./parsing_model/checkpoint', '79999_iter.pth')
    parseNet.load_state_dict(torch.load(save_pth))
    parseNet.eval()

    root_dir = f'{opt.dataset}/test'
    id_image_path1 = './id_imgs/m5.png'
    id_image_path2 = './id_imgs/f2.png'

    output_root = f'{opt.out_root}/{opt.run_name}'
    temp_swap = "temp_swaps"

    os.makedirs(output_root, exist_ok=True)
    os.makedirs(temp_swap, exist_ok=True)

    loss_log_path = os.path.join(output_root, "loss_log.json")

    if not os.path.exists(loss_log_path):
        with open(loss_log_path, "w") as f:
            json.dump([], f)
    
    loss_log = []

    id_paths = {
        "id1": id_image_path1,
        "id2": id_image_path2
    }

    id_latents = {}
    for k, path in id_paths.items():
        img_id = cv2.imread(path)
        img_id_crop, _ = app.get(img_id, 224) 
        img_id_tensor = _totensor(cv2.cvtColor(img_id_crop[0], cv2.COLOR_BGR2RGB)).unsqueeze(0).cuda()
        latent_id = model.ID_latent(img_id_tensor)
        id_latents[k] = latent_id
    
    
    loss_all = {
        "id1": {"id": [], "au": [], "pau": [], "feat": [], "rec": [], "agr": [], "vel": [], "corr": []},
        "id2": {"id": [], "au": [], "pau": [], "feat": [], "rec": [], "agr": [], "vel": [], "corr": []}
    }

    sample_per_sbj = 10
    for subject in tqdm(os.listdir(root_dir), desc='Evaluating images'):

        subject_path = os.path.join(root_dir, subject)
        if not os.path.isdir(subject_path):
            continue

        images = [f for f in os.listdir(subject_path) if f.lower().endswith((".jpg",".png",".jpeg"))]
        if len(images) < sample_per_sbj:
            continue

        chosen = random.sample(images, sample_per_sbj)

        sources = []
        swaps = {"id1": [], "id2": []}

        loss_sbj = {
            "id1": {"id":0,"au":0,"pau":0, "feat":0, "rec":0, "agr": 0, "vel": 0, "corr": 0},
            "id2": {"id":0,"au":0,"pau":0, "feat":0, "rec":0, "agr": 0, "vel": 0, "corr": 0}
        }

        for i, img in enumerate(chosen):

            src_path = os.path.join(subject_path, img)
            sources.append(src_path)

            match = re.search(r'(.*_frame_)(\d+)(\.\w+)', img)
            if match:
                prefix, frame_idx_str, ext = match.groups()
                num_digits = len(frame_idx_str) # 5 digits
                frame_idx = int(frame_idx_str)
                next_frame_idx = frame_idx + 1
                img2 = f"{prefix}{next_frame_idx:0{num_digits}d}{ext}"

                if not os.path.exists(img2):
                    prev_frame_idx = max(0, frame_idx - 1)
                    img2 = f"{prefix}{prev_frame_idx:0{num_digits}d}{ext}"
            else:
                # Fallback when the pattern does not match
                img2 = img
            src_path2 = os.path.join(subject_path, img2)
            for key, id_latent in id_latents.items():

                swap_path = os.path.join(temp_swap, f"{subject}_{key}_{i}.jpg")

                loss = Test(
                    model, app,
                    parseNet,
                    id_latent,
                    src_path,
                    src_path2,
                    swap_path,
                    no_simswaplogo=True
                )

                loss_sbj[key]["id"]  += loss['loss_id'].item()
                loss_sbj[key]["pau"] += loss['per_au_loss']
                loss_sbj[key]["au"]  += loss['loss_au'].item()
                loss_sbj[key]["feat"]  += loss['loss_feat'].item()
                loss_sbj[key]["rec"]  += loss['loss_rec'].item()
                loss_sbj[key]["agr"] += loss['pau_agreement']
                loss_sbj[key]["vel"] += loss['pau_vel']
                loss_sbj[key]["corr"] += loss['pau_corr']

                
                swaps[key].append(swap_path)

        # Mean for each subject
        for key in ["id1","id2"]:
            loss_sbj[key]["id"] /= sample_per_sbj
            loss_sbj[key]["au"] /= sample_per_sbj
            loss_sbj[key]["pau"] /= sample_per_sbj
            loss_sbj[key]["feat"] /= sample_per_sbj
            loss_sbj[key]["rec"] /= sample_per_sbj
            loss_sbj[key]["pau"] /= sample_per_sbj
            loss_sbj[key]["agr"] /= sample_per_sbj
            loss_sbj[key]["vel"] /= sample_per_sbj
            loss_sbj[key]["corr"] /= sample_per_sbj

            for k in ["id","au","pau","feat","rec", "agr", "vel", "corr"]:
                loss_all[key][k].append(loss_sbj[key][k])

        save_path = os.path.join(output_root, f"{subject}_grid.jpg")

        create_subject_grid(
            id_image_path1,
            id_image_path2,
            sources,
            swaps["id1"][:3] + swaps["id2"][:3],
            save_path
        )

        log_data = {
            "subject": subject,
            "loss1_id_m": float(loss_sbj["id1"]["id"]),
            "loss1_au_m": float(loss_sbj["id1"]["au"]),
            "loss1_per_au_m": loss_sbj["id1"]["pau"].tolist(),
            "loss1_feat_m": float(loss_sbj["id1"]["feat"]),
            "loss1_rec_m": float(loss_sbj["id1"]["rec"]),
            "loss1_agr_m": loss_sbj["id1"]["agr"].tolist(),
            "loss1_vel_m": loss_sbj["id1"]["vel"].tolist(),
            "loss1_corr_m": loss_sbj["id1"]["corr"].tolist(),
            "loss2_id_m": float(loss_sbj["id2"]["id"]),
            "loss2_au_m": float(loss_sbj["id2"]["au"]),
            "loss2_per_au_m": loss_sbj["id2"]["pau"].tolist(),
            "loss2_feat_m": float(loss_sbj["id2"]["feat"]),
            "loss2_rec_m": float(loss_sbj["id2"]["rec"]),
            "loss2_agr_m": loss_sbj["id2"]["agr"].tolist(),
            "loss2_vel_m": loss_sbj["id2"]["vel"].tolist(),
            "loss2_corr_m": loss_sbj["id2"]["corr"].tolist()
        }

        loss_log.append(log_data)

        # print("saved:", save_path)


    log_total = {"subject": "total"}

    for key in ["id1", "id2"]:

        loss_num = key[-1]   # id1 -> 1, id2 -> 2

        # scalar losses: id, au
        for k in ["id", "au","feat","rec"]:
            avg, se = scalar_stats(loss_all[key][k])
            log_total[f"loss{loss_num}_{k}_avg"] = avg
            log_total[f"loss{loss_num}_{k}_se"] = se

        # vector loss: pau per AU
        for k in ["pau", "agr", "vel", "corr"]:
            avg, se = vector_stats(loss_all[key][k])
            log_total[f"loss{loss_num}_{k}_avg"] = avg
            log_total[f"loss{loss_num}_{k}_se"] = se

    loss_log.append(log_total)

    with open(loss_log_path, "w") as f:
        json.dump(loss_log, f, indent=2, separators=(',', ': '))


def Eval_ID(opt):
    model = create_model(opt)
    model.eval()

    app = Face_detect_crop(name="buffalo_l", root="./insightface_func/models")
    app.prepare(ctx_id=0, det_thresh=0.6, det_size=(256, 256), mode="None")

    parseNet = BiSeNet(n_classes=19)
    parseNet.cuda()
    save_pth = os.path.join('./parsing_model/checkpoint', '79999_iter.pth')
    parseNet.load_state_dict(torch.load(save_pth))
    parseNet.eval()

    # root_dir = '../UT_data_images_cropped/test'
    root_dir = f'{opt.dataset}/test'

    id_root = './id_imgs'
    id_list = os.listdir(id_root)
    id_keys = {'m': [], 'f': []}
    ids = {'m': [], 'f': []}
    id_paths = {}
    loss_all = {}
    for file in id_list:
        if file.lower().endswith((".png")):
            file_name = os.path.splitext(file)[0] 
            file_path = os.path.join(id_root, file)
            if file_name.lower().startswith('m'):
                id_keys['m'].append(file_name)
                ids['m'].append(file_path)
            else:
                id_keys['f'].append(file_name)
                ids['f'].append(file_path)
            id_paths[file_name] = file_path
            loss_all[file_name] = {"id": [], "au": [], "pau": [], "feat": [], "rec": [], "agr": []}


    # print(id_paths)
    output_root = f'{opt.out_root}/{opt.run_name}'
    temp_swap = "temp_swaps"

    os.makedirs(output_root, exist_ok=True)
    os.makedirs(temp_swap, exist_ok=True)

    loss_log_path = os.path.join(output_root, "loss_log_id.json")

    if not os.path.exists(loss_log_path):
        with open(loss_log_path, "w") as f:
            json.dump([], f)
    
    loss_log = []

    id_latents = {}
    for k, path in id_paths.items():
        img_id = cv2.imread(path)
        img_id_crop, _ = app.get(img_id, 224) 
        img_id_tensor = _totensor(cv2.cvtColor(img_id_crop[0], cv2.COLOR_BGR2RGB)).unsqueeze(0).cuda()
        latent_id = model.ID_latent(img_id_tensor)
        id_latents[k] = latent_id
    

    female_subjects = ['PD-S01', 'PD-S08']
    sample_per_sbj = 10
    for subject in tqdm(os.listdir(root_dir), desc='Evaluating different IDs'):

        subject_path = os.path.join(root_dir, subject)
        if not os.path.isdir(subject_path):
            continue

        images = [f for f in os.listdir(subject_path) if f.lower().endswith((".jpg",".png",".jpeg"))]
        if len(images) < sample_per_sbj:
            continue

        chosen = random.sample(images, sample_per_sbj)

        sources = []
        gender = 'f' if subject in female_subjects else 'm'
        swaps = {f: [] for f in id_keys[gender]}

        loss_sbj = {f : {"id":0,"au":0,"pau":0, "feat":0, "rec":0, "agr":0} for f in id_keys[gender]}


        for i, img in enumerate(chosen):

            src_path = os.path.join(subject_path, img)
            sources.append(src_path)

            for key in id_keys[gender]:
                id_latent = id_latents[key]
                swap_path = os.path.join(temp_swap, f"{subject}_{key}_{i}.jpg")

                loss = Test(
                    model, app,
                    parseNet,
                    id_latent,
                    src_path,
                    swap_path,
                    no_simswaplogo=True
                )

                loss_sbj[key]["id"]  += loss['loss_id'].item()
                loss_sbj[key]["pau"] += loss['per_au_loss']
                loss_sbj[key]["au"]  += loss['loss_au'].item()
                loss_sbj[key]["feat"]  += loss['loss_feat'].item()
                loss_sbj[key]["rec"]  += loss['loss_rec'].item()
                loss_sbj[key]["agr"]  += loss['pau_agreement']

                swaps[key].append(swap_path)

        # Mean for each subject
        for key in id_keys[gender]:
            loss_sbj[key]["id"] /= sample_per_sbj
            loss_sbj[key]["au"] /= sample_per_sbj
            loss_sbj[key]["pau"] /= sample_per_sbj
            loss_sbj[key]["feat"] /= sample_per_sbj
            loss_sbj[key]["rec"] /= sample_per_sbj
            loss_sbj[key]["agr"] /= sample_per_sbj

            for k in ["id","au","pau","feat","rec", "agr"]:
                loss_all[key][k].append(loss_sbj[key][k])

        save_path = os.path.join(output_root, f"{subject}_id_grid.jpg")
        grid_swaps = [swaps[k][0] for k in id_keys[gender]]
        create_id_grid(
            sources[0],
            ids[gender],
            grid_swaps,
            save_path
        )


    log_total = {"subject": "total"}

    for key in id_keys['f'] + id_keys['m']:

        # scalar losses: id, au
        for k in ["id", "au","feat","rec"]:
            avg, se = scalar_stats(loss_all[key][k])
            log_total[f"loss_{key}_{k}_avg"] = avg
            log_total[f"loss_{key}_{k}_se"] = se
        for k in ["pau", "agr"]:
            # vector loss: pau per AU
            avg, se = vector_stats(loss_all[key][k])
            log_total[f"loss_{key}_{k}_avg"] = avg
            log_total[f"loss_{key}_{k}_se"] = se

    loss_log.append(log_total)

    with open(loss_log_path, "w") as f:
        json.dump(loss_log, f, indent=2, separators=(',', ': '))


'''
# confusion

    else:
        model = create_model(opt)
        model.eval()

        app = Face_detect_crop(name="buffalo_l", root="./insightface_func/models")
        app.prepare(ctx_id=0, det_thresh=0.6, det_size=(256, 256), mode="None")


        root_dir = '../UT_data_images_cropped/test'
        id_image_path1 = './demo_file/ronaldo.jpg'
        id_image_path2 = './demo_file/angelinajolie.jpg'

        output_root = f'./output/test_samples/{opt.run_name}'
        temp_swap = "temp_swaps"

        os.makedirs(output_root, exist_ok=True)
        os.makedirs(temp_swap, exist_ok=True)

        loss_log_path = os.path.join(output_root, "confusion_log.json")

        if not os.path.exists(loss_log_path):
            with open(loss_log_path, "w") as f:
                json.dump([], f)
        

        id_paths = {
            "id1": id_image_path1,
            "id2": id_image_path2
        }

        real_all = {"id1":[], "id2":[]}
        fake_all = {"id1":[], "id2":[]}

        for subject in os.listdir(root_dir):

            subject_path = os.path.join(root_dir, subject)
            if not os.path.isdir(subject_path):
                continue

            images = [f for f in os.listdir(subject_path) if f.lower().endswith((".jpg",".png",".jpeg"))]
            if len(images) < 10:
                continue

            chosen = random.sample(images, 10)

            for i, img in enumerate(chosen):

                src_path = os.path.join(subject_path, img)
                # print(src_path)

                for key, id_path in id_paths.items():

                    swap_path = os.path.join(temp_swap, f"{subject}_{key}_{i}.jpg")

                    loss = Test(
                        model, app,
                        id_path,
                        src_path,
                        swap_path,
                        use_mask=True,
                        no_simswaplogo=True
                    )
                    # print(loss[0].sum())
                    real_all[key].append(loss[0])
                    fake_all[key].append(loss[1])

        
        log_total = {"id1":{}, "id2":{}}

        au_names = ["AU01", "AU02", "AU04", "AU05", "AU06", "AU07", "AU09", "AU10", 
                "AU12", "AU14", "AU15", "AU17", "AU20", "AU23", "AU25", "AU26", "AU28", "AU45"]

        for key in ["id1", "id2"]:
            real_arr = np.vstack(real_all[key])
            fake_arr = np.vstack(fake_all[key])
                
            fig, axes = plt.subplots(3, 6, figsize=(20, 12))
            axes = axes.flatten()

            for i, n in enumerate(au_names):
                real = real_arr[:, i]
                fake = fake_arr[:, i]

                TN = int(np.sum((real == 0) & (fake == 0)))
                FP = int(np.sum((real == 0) & (fake == 1)))
                FN = int(np.sum((real == 1) & (fake == 0)))
                TP = int(np.sum((real == 1) & (fake == 1)))

                log_total[key][n] = {"TN":TN, "FP":FP, "FN":FN, "TP":TP}

                cm = np.array([[TN, FP],
                       [FN, TP]])

                ax = axes[i]
                im = ax.imshow(cm, cmap="Blues")

                for x in range(2):
                    for y in range(2):
                        ax.text(y, x, cm[x, y], ha="center", va="center", color="black")

                ax.set_title(n)
                ax.set_xticks([0,1])
                ax.set_yticks([0,1])
                ax.set_xticklabels(["Pred 0", "Pred 1"])
                ax.set_yticklabels(["True 0", "True 1"])

            plt.suptitle(f"Confusion Matrices - {key}", fontsize=16)

            plt.tight_layout(rect=[0, 0, 1, 0.97])

            save_path = os.path.join(output_root, f"confusion_all_{key}.png")
            plt.savefig(save_path)
            plt.close()

        with open(loss_log_path, "w") as f:
            json.dump(log_total, f, indent=2, separators=(',', ': '))
'''
