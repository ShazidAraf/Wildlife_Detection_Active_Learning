import torch
import cv2
import os,sys
import numpy as np
import pandas as pd
from pathlib import Path
from matplotlib import pyplot as plt
# from dataloader import PrairieDogYOLODataset, prairie_dog_collate_fn
import pdb
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
from scipy.special import softmax
from torch.utils.data import DataLoader
import copy
# sys.path.insert(0, os.path.abspath('./yolov5'))

from models.experimental import attempt_load
import torch.nn.functional as F
import torchvision.ops as ops
# from detection_utils import *
from CALD import *
from CALD_utils import *

# from utils.loss import ComputeLoss   

def compute_entropy(row, num_classes=2,T=1.0):
    # Get raw class scores (not yet softmaxed)
    raw_scores = np.array([row[f'class_{j}_prob'] for j in range(num_classes)])/T
    
    # Apply softmax
    # probs = softmax(raw_scores)
    probs = raw_scores 

    # Compute entropy
    entropy = -np.sum(probs * np.log2(probs + 1e-8))  # Add epsilon to avoid log(0)
    return entropy


def AL_Selection(
    model,
    batch_imgs,
    preds,
    probabilities,
    budget=0.1,
    n_aug=6,
    device='cuda',
    labelled_pool_dir='labelled_pool'):

    All_Box_Entropy = []
    All_Box_Weights = []
    Weighted_all_Box_Entropy = []
    All_Image_Scores = []
    img_scores = []

    batch_size = batch_imgs.shape[0]


    # Separate predictions containing class 0
    class_0_indices = []
    class_0_counts = []

    for idx, pred in enumerate(preds):
        # Count how many times class 0 appears in this image
        if isinstance(pred, torch.Tensor):
            pred_classes = pred[..., 5].cpu().numpy()
        else:
            pred_classes = pred[..., 5]
        count_class_0 = np.sum(pred_classes == 0)
        class_0_counts.append(count_class_0)

        if count_class_0 > 0:
            class_0_indices.append(idx)

    # Sort indices in descending order based on class_0_counts
    sorted_class_0 = sorted(zip(class_0_indices, [class_0_counts[i] for i in class_0_indices]), key=lambda x: x[1], reverse=True)
    class_0_indices_sorted = [idx for idx, _ in sorted_class_0]


    for i in range(batch_imgs.shape[0]):

        single_image = batch_imgs[i].unsqueeze(0).to(device)
        pairs = get_augmented_pairs(single_image, model, n_aug, device=device)

        scores_pairs = []
        ref_box_weights = []

        for pair in pairs:
            ref_df = pair['ref_df']
            aug_df = pair['aug_df']

            score_pair, weights = compute_image_inconsistency_with_missing_match(
                ref_df, aug_df, beta=0, iou_thresh=0.1, num_classes=2, lambda_penalty=1.0
            )

            scores_pairs.append(score_pair)
            ref_box_weights.append(weights)

        
        image_mean_score = np.mean(scores_pairs)
        img_scores.append(image_mean_score)

        # Compute mean weights only if ref_box_weights are non-empty and contain non-empty lists
        if ref_box_weights and any(len(w) > 0 for w in ref_box_weights):
            # Filter out empty lists
            non_empty_weights = [np.array(w) for w in ref_box_weights if len(w) > 0]
            non_empty_weights = np.array(non_empty_weights)
            boxes_mean_weight = np.mean(non_empty_weights, axis=0)
            
        else:
            boxes_mean_weight = np.array([])

        assert ref_df.shape[0] == len(boxes_mean_weight), "Mismatch in number of reference boxes and weights"


        if ref_df.shape[0] > 0:
            Entropy = ref_df.apply(lambda row: compute_entropy(row, T=0.7), axis=1)
            All_Box_Weights.append(boxes_mean_weight)
            All_Box_Entropy.append(np.array(Entropy))
            Weighted_all_Box_Entropy.append(np.array(Entropy) * boxes_mean_weight)
            All_Image_Scores.append(image_mean_score * np.mean(np.array(Entropy) * boxes_mean_weight))
        else:
            All_Box_Weights.append([])
            All_Box_Entropy.append([])
            Weighted_all_Box_Entropy.append([])
            All_Image_Scores.append(image_mean_score)

    # Selection logic after batch
    # overall_scores = np.array(img_scores) * np.array(Image_Entropy_scores)
    overall_scores = np.array(All_Image_Scores)
    assert len(overall_scores) == batch_imgs.shape[0], "Mismatch in number of images and scores"


    sorted_indices = np.argsort(overall_scores)[::-1]

    new_ordered_indices = class_0_indices_sorted.copy()
    for ii in sorted_indices:
        if ii not in class_0_indices_sorted:
            new_ordered_indices.append(ii)

    # if len(class_0_indices_sorted) > 0:
        
    #     print(sorted_class_0)
    #     print(sorted_indices)
    #     print(new_ordered_indices)
    #     pdb.set_trace()

    top_indices = new_ordered_indices[:int(batch_size * budget)]

    return top_indices

    
