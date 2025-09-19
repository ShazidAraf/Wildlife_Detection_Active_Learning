# YOLOv5 🚀 by Ultralytics, AGPL-3.0 license
"""
Validate a trained YOLOv5 detection model on a detection dataset.

Usage:
    $ python val.py --weights yolov5s.pt --data coco128.yaml --img 640

Usage - formats:
    $ python val.py --weights yolov5s.pt                 # PyTorch
                              yolov5s.torchscript        # TorchScript
                              yolov5s.onnx               # ONNX Runtime or OpenCV DNN with --dnn
                              yolov5s_openvino_model     # OpenVINO
                              yolov5s.engine             # TensorRT
                              yolov5s.mlmodel            # CoreML (macOS-only)
                              yolov5s_saved_model        # TensorFlow SavedModel
                              yolov5s.pb                 # TensorFlow GraphDef
                              yolov5s.tflite             # TensorFlow Lite
                              yolov5s_edgetpu.tflite     # TensorFlow Edge TPU
                              yolov5s_paddle_model       # PaddlePaddle
"""

import argparse, pdb, inspect
import json, yaml
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]  # YOLOv5 root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative

from models.yolo import Model
# from models.common import DetectMultiBackend
from utils.general import check_suffix, intersect_dicts
from utils.callbacks import Callbacks
from utils.loss import ComputeLoss
from utils.dataloaders import create_dataloader
from utils.general import (
    LOGGER,
    TQDM_BAR_FORMAT,
    Profile,
    check_dataset,
    check_img_size,
    check_requirements,
    check_yaml,
    coco80_to_coco91_class,
    colorstr,
    increment_path,
    non_max_suppression_modified,
    non_max_suppression,
    print_args,
    scale_boxes,
    xywh2xyxy,
    xyxy2xywh,
    check_amp
)



from utils.metrics import ConfusionMatrix, ap_per_class, box_iou
from utils.plots import output_to_target, plot_images, plot_val_study
from utils.torch_utils import select_device, smart_inference_mode, smart_optimizer


import shutil
from utils_model import *
import time

from sample_selection_v2 import *
from AL_train import train
from Augmentation import Augmentation_Module

def load_model(weights_path, device='cuda:0', fp16=False,cfg=None, hyp=None):
    """
    Load a YOLOv5 model from checkpoint with automatic config and hyperparameter handling.
    
    Args:
        weights_path (str): Path to checkpoint file
        cfg (str, optional): Path to model yaml config. If None, extracted from checkpoint
        hyp (dict, optional): Hyperparameters. If None, extracted from checkpoint
        nc (int, optional): Number of classes. If None, extracted from checkpoint
        device (str): Device to load model on
        fp16 (bool): Whether to use half precision
        
    Returns:
        model (nn.Module): Loaded YOLOv5 model
    """
    # Load checkpoint

    ckpt = torch.load(weights_path[0], map_location="cpu")
    cfg = ckpt["model"].yaml
    hyp = ckpt["opt"]["hyp"]
    nc = ckpt["model"].nc

    
    # Create model
    model = Model(ckpt["model"].yaml, ch=3, nc=nc, anchors=hyp.get("anchors")).to(device)  # create
    
    # Load weights
    exclude = []
    csd = ckpt["model"].float().state_dict()  # checkpoint state_dict as FP32
    csd = intersect_dicts(csd, model.state_dict(), exclude=exclude)  # intersect
    model.load_state_dict(csd, strict=False)  # load
    LOGGER.info(f"Transferred {len(csd)}/{len(model.state_dict())} items from {weights_path}")  # report
    
    return model, cfg, hyp



def save_one_txt(predn, save_conf, shape, file):
    # Save one txt result
    gn = torch.tensor(shape)[[1, 0, 1, 0]]  # normalization gain whwh
    for *xyxy, conf, cls in predn.tolist():
        xywh = (xyxy2xywh(torch.tensor(xyxy).view(1, 4)) / gn).view(-1).tolist()  # normalized xywh
        line = (cls, *xywh, conf) if save_conf else (cls, *xywh)  # label format
        with open(file, "a") as f:
            f.write(("%g " * len(line)).rstrip() % line + "\n")


def save_one_json(predn, jdict, path, class_map):
    # Save one JSON result {"image_id": 42, "category_id": 18, "bbox": [258.15, 41.29, 348.26, 243.78], "score": 0.236}
    image_id = int(path.stem) if path.stem.isnumeric() else path.stem
    box = xyxy2xywh(predn[:, :4])  # xywh
    box[:, :2] -= box[:, 2:] / 2  # xy center to top-left corner
    for p, b in zip(predn.tolist(), box.tolist()):
        jdict.append(
            {
                "image_id": image_id,
                "category_id": class_map[int(p[5])],
                "bbox": [round(x, 3) for x in b],
                "score": round(p[4], 5),
            }
        )


def process_batch(detections, labels, iouv):
    """
    Return correct prediction matrix.

    Arguments:
        detections (array[N, 6]), x1, y1, x2, y2, conf, class
        labels (array[M, 5]), class, x1, y1, x2, y2
    Returns:
        correct (array[N, 10]), for 10 IoU levels
    """
    correct = np.zeros((detections.shape[0], iouv.shape[0])).astype(bool)
    # pdb.set_trace()
    iou = box_iou(labels[:, 1:], detections[:, :4])
    correct_class = labels[:, 0:1] == detections[:, 5]
    for i in range(len(iouv)):
        x = torch.where((iou >= iouv[i]) & correct_class)  # IoU > threshold and classes match
        if x[0].shape[0]:
            matches = torch.cat((torch.stack(x, 1), iou[x[0], x[1]][:, None]), 1).cpu().numpy()  # [label, detect, iou]
            if x[0].shape[0] > 1:
                matches = matches[matches[:, 2].argsort()[::-1]]
                matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
                # matches = matches[matches[:, 2].argsort()[::-1]]
                matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
            correct[matches[:, 1].astype(int), i] = True
    return torch.tensor(correct, dtype=torch.bool, device=iouv.device)



def run(
    data,
    weights=None,  # model.pt path(s)
    batch_size=32,  # batch size
    imgsz=640,  # inference size (pixels)
    conf_thres=0.001,  # confidence threshold
    iou_thres=0.6,  # NMS IoU threshold
    max_det=300,  # maximum detections per image
    task="val",  # train, val, test, speed or study
    device="",  # cuda device, i.e. 0 or 0,1,2,3 or cpu

    budget=0.2,  # Budget slices for annotated samples
    n_aug=6,  # Number of augmentations
    n_epoch = 1,  # Number of epochs for training on selected samples
    freq=20,  # Frequency of active learning
    threshold_memory_factor=2,

    ema_flag=1,  # Use EMA Yes/No ???
    aug_flag = 1,  # Use Augmentation Yes/No ???
    ema_momentum=0.998,  # EMA momentum for model updates

    single_cls=False,  # treat as single-class dataset
    augment=False,  # augmented inference
    verbose=False,  # verbose output
    save_txt=False,  # save results to *.txt
    save_hybrid=False,  # save label+prediction hybrid results to *.txt
    save_conf=False,  # save confidences in --save-txt labels
    save_json=False,  # save a COCO-JSON results file
    workers=2,  # number of dataloader workers
    project=ROOT / "runs/val",  # save to project/name
    name="exp",  # save to project/name
    exist_ok=False,  # existing project/name ok, do not increment
    half=True,  # use FP16 half-precision inference
    dnn=False,  # use OpenCV DNN for ONNX inference
    model=None,
    dataloader=None,
    save_dir=Path(""),
    plots=True,
    callbacks=Callbacks(),
):
    # Load model
    model,cfg,hyp = load_model(weights, device=device)
    # model,cfg,hyp = load_model('/home/eegrad/mdislam/BISQUE/RareSpot/checkpoint/RareSpotWeights.pt', device=device)
    
    
    model.hyp = hyp
    model.fp16 = False
    data = check_dataset(data)
    device = select_device(device, batch_size=batch_size)


    pad = 0
    rect = True
    stride = 32
    nc = cfg["nc"]  # number of classes

    # dataloader = create_dataloader(
    #     data[task],
    #     imgsz,
    #     batch_size,
    #     stride,
    #     single_cls,
    #     pad=pad,
    #     rect=rect,
    #     workers=2,
    #     prefix=colorstr(f"{task}: "),
    # )[0]

    dataloader = create_dataloader(
        data[task],
        imgsz,
        batch_size,
        stride,
        single_cls=False,
        hyp=hyp,
        augment=False,
        rect=rect,
        rank=-1,
        workers=2,
        image_weights=False,
        quad=False,
        prefix=colorstr("test: "),
        shuffle=False
    )[0]



    cuda = device.type != "cpu"
    is_coco = isinstance(data.get("val"), str) and data["val"].endswith(f"coco{os.sep}val2017.txt")  # COCO dataset
    nc = 1 if single_cls else int(data["nc"])  # number of classes
    iouv = torch.linspace(0.5, 0.95, 10, device=device)  # iou vector for mAP@0.5:0.95
    niou = iouv.numel()

    seen = 0
    confusion_matrix = ConfusionMatrix(nc=nc)
    names = model.names if hasattr(model, "names") else model.module.names  # get class names
    if isinstance(names, (list, tuple)):  # old format
        names = dict(enumerate(names))
    class_map = coco80_to_coco91_class() if is_coco else list(range(1000))
    s = ("%22s" + "%11s" * 6) % ("Class", "Images", "Instances", "P", "R", "mAP50", "mAP50-95")
    tp, fp, p, r, f1, mp, mr, map50, ap50, map = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    dt = Profile(device=device), Profile(device=device), Profile(device=device)  # profiling times
    loss = torch.zeros(4, device=device)
    jdict, stats, ap, ap_class = [], [], [], []
    callbacks.run("on_val_start")
    pbar = tqdm(dataloader, desc=s, bar_format=TQDM_BAR_FORMAT)  # progress bar
    
    if ema_flag==1:
        if aug_flag==1:
            EXP_NAME = f"TEST_freq_{freq}_Budget_{budget}_AUG_{aug_flag}_EMA_{ema_momentum}_naug_{n_aug}_n_epoch_{n_epoch}_batch_size_{batch_size}"
        else:
            EXP_NAME = f"TEST_freq_{freq}_Budget_{budget}_EMA_{ema_momentum}_naug_{n_aug}_n_epoch_{n_epoch}_batch_size_{batch_size}"

    else:
        if aug_flag==1:
            EXP_NAME = f"TEST_freq_{freq}_Budget_{budget}_AUG_{aug_flag}_BackPropagation_naug_{n_aug}_n_epoch_{n_epoch}_batch_size_{batch_size}"
        else:
            EXP_NAME = f"TEST_freq_{freq}_Budget_{budget}_BackPropagation_naug_{n_aug}_n_epoch_{n_epoch}_batch_size_{batch_size}"


    # AL Dir
    labelled_pool_dir = os.path.join(os.getcwd(), 'labelled_pool',EXP_NAME)
    plot_debug_dir = os.path.join(os.getcwd(), 'debug_plots', EXP_NAME)
    # loss_dir = os.path.join(os.getcwd(), 'loss')
    save_dir = Path(os.path.join(os.getcwd(), 'Results', EXP_NAME))

    if os.path.exists(labelled_pool_dir):
        shutil.rmtree(labelled_pool_dir)

    if os.path.exists(plot_debug_dir):
        shutil.rmtree(plot_debug_dir)

    if os.path.exists(save_dir):
        shutil.rmtree(save_dir)

    images_dir = os.path.join(labelled_pool_dir, 'images')
    labels_dir = os.path.join(labelled_pool_dir, 'labels')
    

    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(labels_dir, exist_ok=True)
    # os.makedirs(loss_dir, exist_ok=True)
    os.makedirs(save_dir, exist_ok=True)

    if aug_flag==1:
        aug = Augmentation_Module(data_dir=labelled_pool_dir)
    
    text_file_name = os.path.join(save_dir, f"{EXP_NAME}.txt")
    loss_text_file = os.path.join(save_dir, 'loss_info.txt')

    if os.path.exists(loss_text_file):
        os.remove(loss_text_file)
    
    compute_loss = ComputeLoss(model)
    AL_round = 0
    model.eval()  # eval mode
    # model = set_model_trainable(model, trainable=False)

    ALL_LOSSES = torch.zeros(4)  # Initialize ALL_LOSSES tensor
    BUFFER = []

    

    for batch_i, (im, targets, paths, shapes) in enumerate(pbar):

        # BUFFER.append((im, targets, paths, shapes))  # Store the batch in BUFFER
        targets_orig = copy.deepcopy(targets)  # for callbacks
        

        if cuda:
            im = im.to(device, non_blocking=True)
            targets = targets.to(device)
        im = im.half() if half else im.float()  # uint8 to fp16/32
        im /= 255  # 0 - 255 to 0.0 - 1.0
        nb, _, height, width = im.shape  # batch size, channels, height, width
        # print(im.shape)
        with torch.no_grad():
            preds_out,P3,P4,P5 = model(im, augment=False,return_features=True)
            preds, train_out = preds_out

        loss,loss_items,loss_weights = compute_loss(train_out, targets.to(device), P3, P4, P5)
        

        ALL_LOSSES+= loss_items.cpu()

        targets[:, 2:] *= torch.tensor((width, height, width, height), device=device)  # to pixels
        # lb = [targets[targets[:, 0] == i, 1:] for i in range(nb)] if save_hybrid else []  # for autolabelling
        lb = []


        preds,probability = non_max_suppression_modified(
            preds, conf_thres, iou_thres, labels=lb, multi_label=True, agnostic=single_cls, max_det=max_det
        ) 

        # preds = non_max_suppression(
        #     preds, conf_thres, iou_thres, labels=lb, multi_label=True, agnostic=single_cls, max_det=max_det
        # ) 

        plot_dir = os.path.join(plot_debug_dir, f"AL_ROUND_{AL_round}")
        os.makedirs(plot_dir, exist_ok=True)

        if batch_i % freq == 0:

            plot_images(im, targets, paths, Path(plot_dir) / f"GT_batch_{batch_i}.jpg", names)
            plot_images(im, output_to_target(preds), paths, Path(plot_dir) / f"Pred_batch_{batch_i}.jpg", names)

        ############# SAMPLE SELECTION for Active Learning #############


        sample_idx = AL_Selection(
            model,
            im,
            preds,
            probability,
            budget=budget,
            n_aug=n_aug,
            device=device,
            
        )

        ########## Sample Observing ###################
        FP_dir = os.path.join(plot_debug_dir, "False_Positive")
        os.makedirs(FP_dir, exist_ok=True)
        FN_dir = os.path.join(plot_debug_dir, "False_Negative")
        os.makedirs(FN_dir, exist_ok=True)

        FP_paths = []
        FP_GT_paths = []
        FN_paths = []
        FN_GT_paths = []

        

        for idx in sample_idx:
            img_name = os.path.basename(paths[idx])
            pred = preds[idx]

            gt_labels = targets[targets[:, 0] == idx]

            if gt_labels.shape[0] > 0:
                gt_labels[:,0] = 0
                gt_labels_copy = copy.deepcopy(gt_labels)
                gt_labels_copy[:, 2:] = xywh2xyxy(gt_labels[:, 2:])


            # False Positives: predicted boxes with no matching ground truth
            fp_mask = torch.ones(pred.shape[0], dtype=bool)
            if gt_labels.shape[0] > 0 and pred.shape[0] > 0:
                iou_matrix = box_iou(gt_labels_copy[:, 2:], pred[:, :4])
                max_iou, _ = iou_matrix.max(dim=0)
                fp_mask = max_iou < 0.5  # IoU threshold for FP

            # False Negatives: ground truth boxes with no matching prediction
            fn_mask = torch.ones(gt_labels.shape[0], dtype=bool)
            if gt_labels.shape[0] > 0 and pred.shape[0] > 0:
                iou_matrix = box_iou(gt_labels_copy[:, 2:], pred[:, :4])
                max_iou, _ = iou_matrix.max(dim=1)
                fn_mask = max_iou < 0.5  # IoU threshold for FN

            # Plot and save False Positives
            if fp_mask.any():
                # pdb.set_trace()
                # fp_pred = pred[fp_mask]
                plot_images(
                    im[idx:idx+1], 
                    output_to_target([pred]), 
                    [paths[idx]],
                    Path(FP_dir) / f"FP_{img_name}", 
                    names
                )
                # pdb.set_trace()
                plot_images(
                    im[idx:idx+1], 
                    gt_labels, 
                    [paths[idx]], 
                    Path(FP_dir) / f"FP_GT_{img_name}", 
                    names
                )
                FP_paths.append(Path(FP_dir) / f"FP_{img_name}")
                FP_GT_paths.append(Path(FP_dir) / f"FP_GT_{img_name}")
                # pdb.set_trace()

            # Plot and save False Negatives
            if fn_mask.any():
                # fn_gt = gt_labels[fn_mask]
                # pdb.set_trace()
                plot_images(
                    im[idx:idx+1], 
                    output_to_target([pred]), 
                    [paths[idx]], 
                    Path(FN_dir) / f"FN_{img_name}", 
                    names
                )
                # pdb.set_trace()
                plot_images(
                    im[idx:idx+1],
                    gt_labels, 
                    [paths[idx]], 
                    Path(FN_dir) / f"FN_GT_{img_name}", 
                    names
                )
                FN_paths.append(Path(FN_dir) / f"FN_{img_name}")
                FN_GT_paths.append(Path(FN_dir) / f"FN_GT_{img_name}")
                # pdb.set_trace()

        time.sleep(0.1)  # Delay for 0.1 seconds
        # Merge FP and FP_GT images side by side and save
        for fp_img, fp_gt_img in zip(FP_paths, FP_GT_paths):


            img1 = cv2.imread(str(fp_img))
            img2 = cv2.imread(str(fp_gt_img))


            if img1 is not None and img2 is not None:
                merged = np.concatenate((img1, img2), axis=1)
                # Annotate merged image with "Pred" and "GT" labels
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 1.2
                thickness = 2
                color_pred = (0, 0, 255)  # Red for prediction
                color_gt = (0, 255, 0)    # Green for ground truth

                # Add "Pred" label on left side
                cv2.putText(merged, "Pred", (30, 50), font, font_scale, color_pred, thickness, cv2.LINE_AA)
                # Add "GT" label on right side
                right_x = img1.shape[1] + 30
                cv2.putText(merged, "GT", (right_x, 50), font, font_scale, color_gt, thickness, cv2.LINE_AA)

                merged_path = fp_img.parent / f"FP_MERGED_{fp_img.name}"
                cv2.imwrite(str(merged_path), merged)

        # Merge FN and FN_GT images side by side and save
        for fn_img, fn_gt_img in zip(FN_paths, FN_GT_paths):


            img1 = cv2.imread(str(fn_img))
            img2 = cv2.imread(str(fn_gt_img))


            if img1 is not None and img2 is not None:
                merged = np.concatenate((img1, img2), axis=1)
                # Annotate merged image with "Pred" and "GT" labels
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 1.2
                thickness = 2
                color_pred = (0, 0, 255)  # Red for prediction
                color_gt = (0, 255, 0)    # Green for ground truth

                # Add "Pred" label on left side
                cv2.putText(merged, "Pred", (30, 50), font, font_scale, color_pred, thickness, cv2.LINE_AA)
                # Add "GT" label on right side
                right_x = img1.shape[1] + 30
                cv2.putText(merged, "GT", (right_x, 50), font, font_scale, color_gt, thickness, cv2.LINE_AA)

                merged_path = fn_img.parent / f"FN_MERGED_{fn_img.name}"
                cv2.imwrite(str(merged_path), merged)
                merged_path = fn_img.parent / f"FN_MERGED_{fn_img.name}"
                cv2.imwrite(str(merged_path), merged)

        # pdb.set_trace()
        delete_files = FP_paths + FP_GT_paths + FN_paths + FN_GT_paths
        

        for f1 in delete_files:
            try:
                if os.path.exists(f1):
                    os.remove(f1)
            except Exception as e:
                print(f"Could not delete {f1}: {e}")

        # if len(delete_files) > 0:
        #     pdb.set_trace()




        ############# SAMPLE SAVING for Active Learning #############

        for idx in sample_idx:
            img_name = os.path.basename(paths[idx])

            # 🔁 Copy image
            src_img_path = paths[idx]
            dst_img_path = os.path.join(images_dir, img_name)
            shutil.copy2(src_img_path, dst_img_path)

            # 🔁 Copy corresponding label file
            label_filename = f"{img_name[0:-4]}.txt"
            src_label_path = src_img_path.replace('images', 'labels').replace('jpg', 'txt')
            dst_label_path = os.path.join(labels_dir, label_filename)

            if os.path.exists(src_label_path):
                shutil.copy2(src_label_path, dst_label_path)


                if aug_flag==1:
                    saved_image_ = cv2.imread(dst_img_path)
                    with open(dst_label_path, 'r') as f:
                        yolo_ann = [np.fromstring(line, sep=' ').tolist() for line in f if line.strip()]
                    aug.save_cropped_images(saved_image_, yolo_ann)

        if aug_flag==1:            
            aug.generate_new_images(n_crops=5, n_aug=5, round=AL_round,draw=False)


        ############# TRAINING on Saved Samples for Active Learning #############
        if len(os.listdir(images_dir)) >= threshold_memory_factor*batch_size and (batch_i+1) % freq == 0:

            with open(loss_text_file, "a") as f:
                f.write(f"Inference Batch {batch_i+1-freq} to {batch_i}: loss_items={(ALL_LOSSES.cpu()/freq).tolist()}, total_loss={sum(loss_weights * ALL_LOSSES.cpu()/freq)}\n")


            model = train(images_dir, model, cfg, hyp, loss_text_file,
                          batch_size=batch_size, n_epoch=n_epoch,
                          AL_round=AL_round, device=device, EXP_NAME=EXP_NAME, 
                          EMA_Update=ema_flag, ema_momentum=ema_momentum)

            model.eval()


            ALL_LOSSES = torch.zeros(4)
            AL_round += 1
            BUFFER = []

        # End of AL 

        for si, pred in enumerate(preds):
            labels = targets[targets[:, 0] == si, 1:]
            nl, npr = labels.shape[0], pred.shape[0]  # number of labels, predictions

            path, shape = Path(paths[si]), shapes[si][0]
            correct = torch.zeros(npr, niou, dtype=torch.bool, device=device)  # init
            seen += 1

            if npr == 0:
                if nl:
                    stats.append((correct, *torch.zeros((2, 0), device=device), labels[:, 0]))
                    if plots:
                        confusion_matrix.process_batch(detections=None, labels=labels[:, 0])
                continue

            # Predictions
            if single_cls:
                pred[:, 5] = 0
            predn = pred.clone()
            scale_boxes(im[si].shape[1:], predn[:, :4], shape, shapes[si][1])  # native-space pred

            # Evaluate
            if nl:
                tbox = xywh2xyxy(labels[:, 1:5])  # target boxes
                scale_boxes(im[si].shape[1:], tbox, shape, shapes[si][1])  # native-space labels
                labelsn = torch.cat((labels[:, 0:1], tbox), 1)  # native-space labels
                # pdb.set_trace()
                correct = process_batch(predn, labelsn, iouv)
                if plots:
                    confusion_matrix.process_batch(predn, labelsn)
            stats.append((correct, pred[:, 4], pred[:, 5], labels[:, 0]))  # (correct, conf, pcls, tcls)

            # Save/log
            if save_txt:
                (save_dir / "labels").mkdir(parents=True, exist_ok=True)
                save_one_txt(predn, save_conf, shape, file=save_dir / "labels" / f"{path.stem}.txt")
            if save_json:
                save_one_json(predn, jdict, path, class_map)  # append to COCO-JSON dictionary
            callbacks.run("on_val_image_end", pred, predn, path, names, im[si])

        # Plot images
        if plots and batch_i % 100 == 0:
            plot_images(im, targets, paths, save_dir / f"val_batch{batch_i}_labels.jpg", names)  # labels
            plot_images(im, output_to_target(preds), paths, save_dir / f"val_batch{batch_i}_pred.jpg", names)  # pred

        callbacks.run("on_val_batch_end", batch_i, im, targets, paths, shapes, preds)

        def get_stats(stats,current_batch, text_file=None):

            # Compute metrics
            stats = [torch.cat(x, 0).cpu().numpy() for x in zip(*stats)]  # to numpy
            if len(stats) and stats[0].any():
                tp, fp, p, r, f1, ap, ap_class = ap_per_class(*stats, plot=plots, save_dir=save_dir, names=names)
                ap50, ap = ap[:, 0], ap.mean(1)  # AP@0.5, AP@0.5:0.95
                mp, mr, map50, map = p.mean(), r.mean(), ap50.mean(), ap.mean()


            nt = np.bincount(stats[3].astype(int), minlength=nc)  # number of targets per class

            # Print results
            pf = "%22s" + "%11i" * 2 + "%11.3g" * 4  # print format
            LOGGER.info(pf % ("all", seen, nt.sum(), mp, mr, map50, map))
            if text_file:
                with open(text_file, "a") as f:
                    f.write(f"Current Batch No: {current_batch}\n")
                    f.write(pf % ("all", seen, nt.sum(), mp, mr, map50, map) + "\n")

            if nt.sum() == 0:
                LOGGER.warning(f"WARNING ⚠️ no labels found in {task} set, can not compute metrics without labels")
            # Print results per class
            for i, c in enumerate(ap_class):
                LOGGER.info(pf % (names[c], seen, nt[c], p[i], r[i], ap50[i], ap[i]))
                if text_file:
                    with open(text_file, "a") as f:
                        f.write(pf % (names[c], seen, nt[c], p[i], r[i], ap50[i], ap[i]) + "\n")



        if batch_i%freq==0 and batch_i>0:
            get_stats(copy.deepcopy(stats),current_batch=batch_i,text_file=text_file_name)

        # if batch_i>50:
        #     break


    get_stats(copy.deepcopy(stats),current_batch=batch_i,text_file=text_file_name)
    # Compute metrics
    stats = [torch.cat(x, 0).cpu().numpy() for x in zip(*stats)]  # to numpy
    if len(stats) and stats[0].any():
        tp, fp, p, r, f1, ap, ap_class = ap_per_class(*stats, plot=plots, save_dir=save_dir, names=names)
        ap50, ap = ap[:, 0], ap.mean(1)  # AP@0.5, AP@0.5:0.95
        mp, mr, map50, map = p.mean(), r.mean(), ap50.mean(), ap.mean()


    nt = np.bincount(stats[3].astype(int), minlength=nc)  # number of targets per class

    # Print results
    pf = "%22s" + "%11i" * 2 + "%11.3g" * 4  # print format
    LOGGER.info(pf % ("all", seen, nt.sum(), mp, mr, map50, map))
    if nt.sum() == 0:
        LOGGER.warning(f"WARNING ⚠️ no labels found in {task} set, can not compute metrics without labels")

    # Print results per class
    if (verbose or (nc < 50)) and nc > 1 and len(stats):
        for i, c in enumerate(ap_class):
            LOGGER.info(pf % (names[c], seen, nt[c], p[i], r[i], ap50[i], ap[i]))

    # Print speeds
    t = tuple(x.t / seen * 1e3 for x in dt)  # speeds per image

    shape = (batch_size, 3, imgsz, imgsz)
    LOGGER.info(f"Speed: %.1fms pre-process, %.1fms inference, %.1fms NMS per image at shape {shape}" % t)

    # Plots
    if plots:
        confusion_matrix.plot(save_dir=save_dir, names=list(names.values()))
        callbacks.run("on_val_end", nt, tp, fp, p, r, f1, ap, ap50, ap_class, confusion_matrix)

    # Save JSON
    if save_json and len(jdict):
        w = Path(weights[0] if isinstance(weights, list) else weights).stem if weights is not None else ""  # weights
        anno_json = str(Path("../datasets/coco/annotations/instances_val2017.json"))  # annotations
        if not os.path.exists(anno_json):
            anno_json = os.path.join(data["path"], "annotations", "instances_val2017.json")
        pred_json = str(save_dir / f"{w}_predictions.json")  # predictions
        LOGGER.info(f"\nEvaluating pycocotools mAP... saving {pred_json}...")
        with open(pred_json, "w") as f:
            json.dump(jdict, f)

        try:  # https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocoEvalDemo.ipynb
            check_requirements("pycocotools>=2.0.6")
            from pycocotools.coco import COCO
            from pycocotools.cocoeval import COCOeval


            anno = COCO(anno_json)  # init annotations api
            pred = anno.loadRes(pred_json)  # init predictions api
            eval = COCOeval(anno, pred, "bbox")
            if is_coco:
                eval.params.imgIds = [int(Path(x).stem) for x in dataloader.dataset.im_files]  # image IDs to evaluate
            eval.evaluate()
            eval.accumulate()
            eval.summarize()
            map, map50 = eval.stats[:2]  # update results (mAP@0.5:0.95, mAP@0.5)
            # Extract small, medium, and large object mAP
            map_small, map_medium, map_large = eval.stats[3:6]

            LOGGER.info(f"mAP@0.5:0.95 (small objects): {map_small:.4f}")
            LOGGER.info(f"mAP@0.5:0.95 (medium objects): {map_medium:.4f}")
            LOGGER.info(f"mAP@0.5:0.95 (large objects): {map_large:.4f}")
        except Exception as e:
            LOGGER.info(f"pycocotools unable to run: {e}")

    # Return results
    model.float()  # for training

    s = f"\n{len(list(save_dir.glob('labels/*.txt')))} labels saved to {save_dir / 'labels'}" if save_txt else ""
    LOGGER.info(f"Results saved to {colorstr('bold', save_dir)}{s}")
    maps = np.zeros(nc) + map
    for i, c in enumerate(ap_class):
        maps[c] = ap[i]
    return (mp, mr, map50, map, *(loss.cpu() / len(dataloader)).tolist()), maps, t



def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default=ROOT / "data/coco128.yaml", help="dataset.yaml path")

    parser.add_argument("--budget", type=float, default=0.2, help="Budget Slices for Annotated Samples")
    parser.add_argument("--n_aug", type=int, default=10, help="Number of augmentations for Active Learning")
    parser.add_argument("--n_epoch", type=int, default=1, help="Number of epochs for training on selected samples")
    parser.add_argument("--freq", type=int, default=20, help="Frequency of active learning")
    parser.add_argument("--threshold_memory_factor", type=float, default=2.0, help="Threshold memory factor")

    parser.add_argument("--ema_flag", type=int, default=1, help="Use EMA Yes/No ???")
    parser.add_argument("--aug_flag", type=int, default=1, help="Use Augmentation Yes/No ???")
    parser.add_argument("--ema_momentum", type=float, default=0.998, help="EMA momentum for model updates")
    


    parser.add_argument("--weights", nargs="+", type=str, default=ROOT / "yolov5s.pt", help="model path(s)")
    parser.add_argument("--batch-size", type=int, default=32, help="batch size")
    parser.add_argument("--imgsz", "--img", "--img-size", type=int, default=640, help="inference size (pixels)")
    parser.add_argument("--conf-thres", type=float, default=0.001, help="confidence threshold")
    parser.add_argument("--iou-thres", type=float, default=0.6, help="NMS IoU threshold")
    parser.add_argument("--max-det", type=int, default=300, help="maximum detections per image")
    parser.add_argument("--task", default="val", help="train, val, test, speed or study")
    parser.add_argument("--device", default="cuda:0", help="cuda device, i.e. 0 or 0,1,2,3 or cpu")
    parser.add_argument("--workers", type=int, default=2, help="max dataloader workers (per RANK in DDP mode)")
    parser.add_argument("--single-cls", action="store_true", help="treat as single-class dataset")
    parser.add_argument("--augment", action="store_true", help="augmented inference")
    parser.add_argument("--verbose", action="store_true", help="report mAP by class")
    parser.add_argument("--save-txt", action="store_true", help="save results to *.txt")
    parser.add_argument("--save-hybrid", action="store_true", help="save label+prediction hybrid results to *.txt")
    parser.add_argument("--save-conf", action="store_true", help="save confidences in --save-txt labels")
    parser.add_argument("--save-json", action="store_true", help="save a COCO-JSON results file")
    parser.add_argument("--project", default=ROOT / "runs/val", help="save to project/name")
    parser.add_argument("--name", default="exp", help="save to project/name")
    parser.add_argument("--exist-ok", action="store_true", help="existing project/name ok, do not increment")
    parser.add_argument("--half", action="store_true", help="use FP16 half-precision inference")
    parser.add_argument("--dnn", action="store_true", help="use OpenCV DNN for ONNX inference")
    opt = parser.parse_args()

    opt.data = check_yaml(opt.data)  # check YAML
    opt.save_json |= opt.data.endswith("coco.yaml")
    opt.save_txt |= opt.save_hybrid
    print_args(vars(opt))
    return opt


def main(opt):
    check_requirements(ROOT / "requirements.txt", exclude=("tensorboard", "thop"))

    if opt.task in ("train", "val", "test"):  # run normally
        if opt.conf_thres > 0.001:  # https://github.com/ultralytics/yolov5/issues/1466
            LOGGER.info(f"WARNING ⚠️ confidence threshold {opt.conf_thres} > 0.001 produces invalid results")
        if opt.save_hybrid:
            LOGGER.info("WARNING ⚠️ --save-hybrid will return high mAP from hybrid labels, not from predictions alone")

        run(**vars(opt))

if __name__ == "__main__":
    opt = parse_opt()
    main(opt)
