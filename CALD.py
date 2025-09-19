import torch
import torchvision.transforms.functional as TF
import random
import os, pdb  
from tqdm import tqdm
import numpy as np
from torchvision.ops import box_iou
from scipy.spatial.distance import jensenshannon
import pandas as pd
from CALD_utils import hflip_boxes, vflip_boxes, rotate, scale, translate
# from detection_utils import inference_image

from utils.general import non_max_suppression_modified

# (
#     LOGGER,
#     TQDM_BAR_FORMAT,
#     Profile,
#     check_dataset,
#     check_img_size,
#     check_requirements,
#     check_yaml,
#     coco80_to_coco91_class,
#     colorstr,
#     increment_path,
#     non_max_suppression_modified,
#     print_args,
#     scale_boxes,
#     xywh2xyxy,
#     xyxy2xywh,
# )


def inference_image(image_tensor,model, conf_thresh=0.50, iou_thresh=0.50,device='cuda'):
    """
    Inference on an input image tensor (with shape and type checks).
    
    Args:
        image_tensor: Input image (can be PIL.Image, np.ndarray, or torch.Tensor)
        conf_thresh: Confidence threshold for post-processing
        iou_thresh: IoU threshold for NMS
    
    Returns:
        df (pd.DataFrame): Inference results after NMS
    """

    image_tensor = image_tensor.to(device)
    model.eval()  # Set model to evaluation mode

    # Run inference (model must return predictions in standard format)
    with torch.no_grad():
        
        PRED,P3,P4,P5 = model(image_tensor, augment=False, visualize=False, return_features=True)

    preds = PRED[0]  # Assuming single image batch, get first element

    preds,probability = non_max_suppression_modified(
        preds, conf_thresh, iou_thresh, labels=[], multi_label=True, agnostic=False, max_det=300
    ) 


    # If no detections, return empty DataFrame

    preds = preds[0]
    if preds is None or len(preds) == 0:
        cols = ['x1', 'y1', 'x2', 'y2', 'score', 'label'] + [f'class_{j}_prob' for j in range(probability[0].shape[1])]
        return pd.DataFrame(columns=cols)

    # Extract components from predictions
    boxes_out = preds[:, :4]  # x1, y1, x2, y2
    scores_out = preds[:, 4]  # confidence scores
    labels_out = preds[:, 5]  # class labels
    class_probs_out = probability[0]  # class probabilities

    # Ensure boxes are within image bounds
    H, W = image_tensor.shape[2:]  # assuming image_tensor is [1, C, H, W]
    boxes_out[:, 0] = boxes_out[:, 0].clamp(0, W - 1)  # x1
    boxes_out[:, 2] = boxes_out[:, 2].clamp(0, W - 1)  # x2
    boxes_out[:, 1] = boxes_out[:, 1].clamp(0, H - 1)  # y1
    boxes_out[:, 3] = boxes_out[:, 3].clamp(0, H - 1)  # y2

    # Create DataFrame records
    records = []
    for i in range(len(boxes_out)):
        row = {
            'x1': boxes_out[i, 0].item(),
            'y1': boxes_out[i, 1].item(),
            'x2': boxes_out[i, 2].item(),
            'y2': boxes_out[i, 3].item(),
            'score': scores_out[i].item(),
            'label': labels_out[i].item()
        }
        for j in range(class_probs_out.shape[1]):
            row[f'class_{j}_prob'] = class_probs_out[i, j].item()
        records.append(row)

    df = pd.DataFrame.from_records(records)

    return df


def get_augmented_pairs(image_tensor, model, n_aug=4, device='cuda'):
    """
    For a given image tensor, apply `n_aug` random augmentations, and for each:
    - Inference on augmented image → aug_df
    - Inference on original image → boxes, then apply augmentation to boxes → ref_df

    Args:
        image_tensor (Tensor): Shape [1, 3, H, W]
        model: Object detection model
        n_aug (int): Number of augmentations
        device (str): 'cuda' or 'cpu'

    Returns:
        List[dict]: Each dict contains:
            - 'aug_df': DataFrame after inference on augmented image
            - 'ref_df': DataFrame with augmented original predictions
    """
    assert image_tensor.shape[0] == 1, "Only batch size 1 is supported"
    image_tensor = image_tensor.to(device)

    # Define a pool of geometric augmentations
    aug_pool = [
        # --- Single geometric transforms ---
        lambda img, boxes: (TF.hflip(img), hflip_boxes(boxes, img.shape[2])),
        lambda img, boxes: (TF.vflip(img), vflip_boxes(boxes, img.shape[1])),
        lambda img, boxes: rotate(img, boxes, angle=90),
        lambda img, boxes: rotate(img, boxes, angle=-90),
        lambda img, boxes: rotate(img, boxes, angle=180),

        # --- Two-way combos: flip + rotate ---
        lambda img, boxes: rotate(*(
            TF.hflip(img), hflip_boxes(boxes, img.shape[2])
        ), angle=90),
        lambda img, boxes: rotate(*(
            TF.hflip(img), hflip_boxes(boxes, img.shape[2])
        ), angle=-90),
        lambda img, boxes: rotate(*(
            TF.hflip(img), hflip_boxes(boxes, img.shape[2])
        ), angle=180),

        lambda img, boxes: rotate(*(
            TF.vflip(img), vflip_boxes(boxes, img.shape[1])
        ), angle=90),
        lambda img, boxes: rotate(*(
            TF.vflip(img), vflip_boxes(boxes, img.shape[1])
        ), angle=-90),
        lambda img, boxes: rotate(*(
            TF.vflip(img), vflip_boxes(boxes, img.shape[1])
        ), angle=180),

        lambda img, boxes: (
            TF.vflip(TF.hflip(img)),
            vflip_boxes(hflip_boxes(boxes, img.shape[2]), img.shape[1])
        ),

        # --- Contrast-level (photometric) transforms ---
        lambda img, boxes: (TF.adjust_brightness(img, brightness_factor=0.7), boxes),
        lambda img, boxes: (TF.adjust_brightness(img, brightness_factor=1.3), boxes),

        lambda img, boxes: (TF.adjust_contrast(img, contrast_factor=0.7), boxes),
        lambda img, boxes: (TF.adjust_contrast(img, contrast_factor=1.5), boxes),

        lambda img, boxes: (TF.adjust_gamma(img, gamma=0.8), boxes),
        lambda img, boxes: (TF.adjust_gamma(img, gamma=1.2), boxes),

        lambda img, boxes: (TF.adjust_saturation(img, saturation_factor=0.7), boxes),
        lambda img, boxes: (TF.adjust_saturation(img, saturation_factor=1.5), boxes),
    ]


    # Split n_aug into 3 parts
    n_geom = n_aug // 3
    n_combo = n_aug // 3
    n_photo = n_aug - n_geom - n_combo

    geom_augs = aug_pool[:5]  # geometric transforms
    combo_augs = aug_pool[5:12]  # combo transforms
    photo_augs = aug_pool[12:]  # photometric transforms

    selected_augs = []
    if n_geom > 0:
        selected_augs += random.sample(geom_augs, min(n_geom, len(geom_augs)))
    if n_combo > 0:
        selected_augs += random.sample(combo_augs, min(n_combo, len(combo_augs)))
    if n_photo > 0:
        selected_augs += random.sample(photo_augs, min(n_photo, len(photo_augs)))
    # selected_augs = aug_pool


    # aug_pool = [
    #     lambda img, boxes: (TF.hflip(img), hflip_boxes(boxes, img.shape[2])),
    #     lambda img, boxes: (TF.vflip(img), vflip_boxes(boxes, img.shape[1])),

    #     lambda img, boxes: rotate(img, boxes, angle=-22.5),
    #     lambda img, boxes: rotate(img, boxes, angle=22.5),

    #     lambda img, boxes: rotate(img, boxes, angle=45),
    #     lambda img, boxes: rotate(img, boxes, angle=-45),

    #     lambda img, boxes: rotate(img, boxes, angle=90),
    #     lambda img, boxes: rotate(img, boxes, angle=-90),
    #     lambda img, boxes: rotate(img, boxes, angle=180),
    #     lambda img, boxes: rotate(img, boxes, angle=-180),
        
    #     lambda img, boxes: scale(img, boxes, scale_factor=0.9),


    #     # lambda img, boxes: translate(img, boxes, shift_x=50, shift_y=50),
    #     # lambda img, boxes: translate(img, boxes, shift_x=50, shift_y=-50),
    #     # lambda img, boxes: translate(img, boxes, shift_x=-50, shift_y=-50),
    #     # lambda img, boxes: translate(img, boxes, shift_x=-50, shift_y=50)
    # ]




    # Get base DataFrame (no augmentation)
    base_df = inference_image(image_tensor, model, device=device)
    if all(col in base_df.columns for col in ['x1', 'y1', 'x2', 'y2']) and not base_df.empty:
        base_boxes = torch.tensor(base_df[['x1', 'y1', 'x2', 'y2']].values, dtype=torch.float32)
    else:
        base_boxes = torch.empty((0, 4), dtype=torch.float32)


    pairs = []

    for aug_func in selected_augs:
        aug_img, ref_boxes = aug_func(image_tensor.squeeze(0), base_boxes)
        aug_img = aug_img.unsqueeze(0).to(device)

        # Inference on augmented image
        aug_df = inference_image(aug_img, model, device=device)

        # Update ref_df using ref_boxes
        ref_df = base_df.copy()
        if not ref_df.empty and ref_boxes.shape[0] == ref_df.shape[0]:
            ref_df[['x1', 'y1', 'x2', 'y2']] = ref_boxes.cpu().numpy()
        else:
            ref_df[['x1', 'y1', 'x2', 'y2']] = torch.empty((ref_df.shape[0], 4)).numpy()

        pairs.append({
            'image': aug_img,
            'aug_df': aug_df,
            'ref_df': ref_df
        })

    return pairs


def compute_iou(box1, box2):
    box1 = torch.tensor(box1).unsqueeze(0)
    box2 = torch.tensor(box2).unsqueeze(0)
    return box_iou(box1, box2).item()

def compute_js_divergence(p, q):
    return jensenshannon(p, q) ** 2  # return squared JS in [0, 1]

def compute_consistency_score(ref_row, aug_row, num_classes=2):
    # Box IoU
    box1 = [ref_row['x1'], ref_row['y1'], ref_row['x2'], ref_row['y2']]
    box2 = [aug_row['x1'], aug_row['y1'], aug_row['x2'], aug_row['y2']]
    Cb = compute_iou(box1, box2)

    # Score Consistency
    s_k = np.array([ref_row[f'class_{j}_prob'] for j in range(num_classes)])
    s_k_ = np.array([aug_row[f'class_{j}_prob'] for j in range(num_classes)])
    js = compute_js_divergence(s_k, s_k_)
    conf_weight = 0.5 * (np.max(s_k) + np.max(s_k_))
    Cs = conf_weight * (1 - js)

    return Cb + Cs  # mk ∈ [0, 2]

def compute_image_inconsistency(ref_df, aug_df, beta=1.3, num_classes=2):
    """
    Matches each ref box with best IoU aug box, then computes mk,
    and finally image-level score M(xu)
    """
    ref_boxes = torch.tensor(ref_df[['x1', 'y1', 'x2', 'y2']].values, dtype=torch.float32)
    aug_boxes = torch.tensor(aug_df[['x1', 'y1', 'x2', 'y2']].values, dtype=torch.float32)
    iou_matrix = box_iou(ref_boxes, aug_boxes)
    matched_aug_indices = torch.argmax(iou_matrix, dim=1)

    m_k_values = []
    for i, aug_idx in enumerate(matched_aug_indices):
        ref_row = ref_df.iloc[i]
        aug_row = aug_df.iloc[aug_idx.item()]
        m_k = compute_consistency_score(ref_row, aug_row, num_classes=num_classes)
        m_k_values.append(m_k)

    m_k_values = np.array(m_k_values)
    M_xu = np.min(np.abs(m_k_values - beta))
    return M_xu, m_k_values  # can return both if needed



def compute_image_inconsistency_with_missing_match(ref_df, aug_df, beta=1.3, iou_thresh=0.1, num_classes=2, lambda_penalty=1.0):


    m_k_values = []
    
    if ref_df.empty and aug_df.empty:
        return 0.0, []

    if (ref_df.empty and not aug_df.empty):
        return 3.0, []
    if (aug_df.empty and not ref_df.empty):
        return 3.0, np.ones(len(ref_df))*3.0

    # Matching detections
    ref_boxes = torch.tensor(ref_df[['x1', 'y1', 'x2', 'y2']].values, dtype=torch.float32)
    aug_boxes = torch.tensor(aug_df[['x1', 'y1', 'x2', 'y2']].values, dtype=torch.float32)
    iou_matrix = box_iou(ref_boxes, aug_boxes)

    for i in range(len(ref_df)):
        ref_row = ref_df.iloc[i]
        s_k = np.array([ref_row[f'class_{j}_prob'] for j in range(num_classes)])

        ious = iou_matrix[i]
        if len(ious) == 0 or ious.max().item() < iou_thresh:
            max_conf = np.max(s_k)
            Cs = max_conf * (1 - 1.0)
            Cb = 0.0
            m_k = Cb + Cs
        else:
            aug_idx = torch.argmax(ious).item()
            aug_row = aug_df.iloc[aug_idx]
            m_k = compute_consistency_score(ref_row, aug_row, num_classes)

        m_k_values.append(m_k)
    m_k_values = np.array(m_k_values)
        
    base_consistency = np.min(m_k_values-beta)
    M = (iou_matrix.max(dim=1).values > iou_thresh).sum().item()
    missing_penalty = lambda_penalty * np.abs((len(ref_df) - M) / len(ref_df))

    return (2 - base_consistency) + missing_penalty, np.array(m_k_values)




