import torch
import numpy as np
import pdb
import scipy.stats
from utils.general import non_max_suppression_modified
import torch
from cald.cald_helper import *
import copy
from PIL import Image
import torchvision.transforms.functional as F
import shutil

def to_tensor(image):
    # If it's already a torch.Tensor
    if isinstance(image, torch.Tensor):
        tensor = image

    # If it's a NumPy array
    elif isinstance(image, np.ndarray):
        if image.max() > 1.0:
            image = image / 255.0
        tensor = torch.tensor(image, dtype=torch.float32)
        if tensor.ndim == 3:  # HWC
            tensor = tensor.permute(2, 0, 1)  # C,H,W

    # If it's a PIL Image
    elif isinstance(image, Image.Image):
        tensor = F.to_tensor(image)

    else:
        raise TypeError(f"Unsupported input type: {type(image)}")

    # Ensure tensor is [B,C,H,W]
    if tensor.ndim == 3:   # Single image [C,H,W]
        tensor = tensor.unsqueeze(0)
    elif tensor.ndim == 2: # Grayscale [H,W]
        tensor = tensor.unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
    elif tensor.ndim != 4:
        raise ValueError(f"Unexpected tensor shape: {tensor.shape}")

    return tensor


def tensor_to_image(tensor):
    # Check if the input is a tensor
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor, got {type(tensor)}")

    # Remove batch dimension if present
    if tensor.ndim == 4:  # [B,C,H,W]
        tensor = tensor.squeeze(0)

    # Convert to PIL Image
    image = F.to_pil_image(tensor)
    return image


def inference_image(image_input, model, conf_thresh=0.50, iou_thresh=0.50, device='cuda'):
    """
    Runs YOLO model on a single image and returns detections in dict format
    compatible with get_uncertainty().
    
    Returns a list [dict] with keys:
        'boxes'      : Tensor [N,4]
        'prob_max'   : Tensor [N] (same as conf scores)
        'scores_cls' : Tensor [N,num_classes] (one-hot style, only detected class has conf score)
        'labels'     : Tensor [N] (class indices)
        'scores'     : Tensor [N] (same as conf scores)
    """

    
    # # Convert PIL image to torch tensor if needed
    # if type(image) == PIL.Image.Image:
    #     image = F.to_tensor(image)


    # if isinstance(image_tensor, np.ndarray):

    #     if np.max(image_tensor) > 1.0:
    #         image_tensor = image_tensor / 255.0

    #     image_tensor = torch.tensor(image_tensor, dtype=torch.float32)


    # elif not isinstance(image_tensor, torch.Tensor):
    #     # Assume PIL image
    #     image_tensor = torch.from_numpy(np.array(image_tensor)).float()
    #     # If image is [H,W,C], convert to [C,H,W]
    #     if image_tensor.ndim == 3:
    #         image_tensor = image_tensor.permute(2, 0, 1)

    # if image_tensor.ndim == 3:
    #     # Shape: [C,H,W] → add batch dimension
    #     image_tensor = image_tensor.unsqueeze(0)



    image_tensor = to_tensor(image_input)
    image_tensor = image_tensor.to(device)
    model.eval()

    # pdb.set_trace()
    with torch.no_grad():
        # pdb.set_trace()
        PRED, P3, P4, P5 = model(image_tensor, augment=False, visualize=False, return_features=True)


    # Apply NMS
    preds, probability = non_max_suppression_modified(
        PRED[0], conf_thresh, iou_thresh,
        labels=[], multi_label=True, agnostic=False, max_det=300
    )
    # pdb.set_trace()
    preds = preds[0]  # first image (since batch=1)

    if preds is None or len(preds) == 0:
        return [{
            'boxes': torch.empty((0, 4), device=device),
            'prob_max': torch.empty((0,), device=device),
            'scores_cls': torch.empty((0, model.nc), device=device),  # num_classes
            'labels': torch.empty((0,), dtype=torch.long, device=device),
            'scores': torch.empty((0,), device=device),
        }]

    # Split YOLO detections
    boxes = preds[:, :4]   # x1,y1,x2,y2
    scores = preds[:, 4]   # confidence
    labels = preds[:, 5].long()  # class index
    
    # Build per-class score matrix (N x num_classes)
    num_classes = model.nc
    scores_cls = torch.zeros((len(preds), num_classes), device=device)
    for i, (conf, cls) in enumerate(zip(scores, labels)):
        scores_cls[i, cls] = conf

    return [{
        'boxes': boxes,
        'prob_max': scores,     # same as conf
        'scores_cls': scores_cls,
        'labels': labels,
        'scores': scores
    }]




def get_uncertainty(task_model, images, augs, num_cls,device):

    # h1,w1 = images[0].shape[1:3]
    # pdb.set_trace()
    for aug in augs:
        if aug not in ['flip', 'multi_ga', 'color_adjust', 'color_swap', 'multi_color_adjust', 'multi_sp', 'cut_out',
                       'multi_cut_out', 'rotation', 'ga', 'sp']:
            print('{} is not in the pre-set augmentations!'.format(aug))

    task_model.eval()
    with torch.no_grad():


        consistency_all = []
        mean_all = []
        cls_all = []

        torch.cuda.synchronize()
        # only support 1 batch size

        # c1 = 0
        for image in images:
            # print("IMAGE NUMBER: ", c1)
            # pdb.set_trace()
            # output = task_model([F.to_tensor(image).cuda()])


            # Shazid
            output = inference_image(image,task_model,device = device)
            output_orig = copy.deepcopy(output)



            ref_boxes, prob_max, ref_scores_cls, ref_labels, ref_scores = output[0]['boxes'], output[0][
                'prob_max'], output[0]['scores_cls'], output[0]['labels'], output[0]['scores']
            if len(ref_scores) > 40:
                inds = np.round(np.linspace(0, len(ref_scores) - 1, 50)).astype(int)
                ref_boxes, prob_max, ref_scores_cls, ref_labels, ref_scores = ref_boxes[inds], prob_max[
                    inds], ref_scores_cls[inds], ref_labels[inds], ref_scores[inds]
            cls_corr = [0] * (num_cls)
            for s, l in zip(ref_scores, ref_labels):
                cls_corr[l] = max(cls_corr[l], s.item())
            cls_corrs = [cls_corr]

            # if output[0]['boxes'].shape[0] == 0:
            #     consistency_all.append(0.0)
            #     cls_all.append(np.mean(cls_corrs, axis=0))
            #     continue
            
            # start augment

            aug_images = []
            aug_boxes = []

            # pdb.set_trace()
            if 'flip' in augs:
                flip_image, flip_boxes = HorizontalFlip(image, ref_boxes)
                # print('flip_image:', flip_image.shape)
                aug_images.append(flip_image.cuda())
                aug_boxes.append(flip_boxes.cuda())
            if 'ga' in augs:
                ga_image = GaussianNoise(image, 16)
                # print('ga_image:', ga_image.shape)
                aug_images.append(ga_image.cuda())
                aug_boxes.append(ref_boxes.cuda())
            if 'multi_ga' in augs:
                for i in range(1, 7):
                    ga_image = GaussianNoise(image, i * 8)
                    # print('multi ga_image:', ga_image.shape)
                    aug_images.append(ga_image.cuda())
                    aug_boxes.append(ref_boxes.cuda())
            if 'color_adjust' in augs:
                color_adjust_image = ColorAdjust(image, 1.5)
                # print('color_adjust_image:', color_adjust_image.shape)
                aug_images.append(color_adjust_image.cuda())
                aug_boxes.append(ref_boxes)
            if 'color_swap' in augs:
                color_swap_image = ColorSwap(image)
                # print('color_swap_image:', color_swap_image.shape)
                aug_images.append(color_swap_image.cuda())
                aug_boxes.append(ref_boxes)
            if 'multi_color_adjust' in augs:
                for i in range(2, 6):
                    color_adjust_image = ColorAdjust(image, i)
                    # print('multi color_adjust_image:', color_adjust_image.shape)
                    aug_images.append(color_adjust_image.cuda())
                    aug_boxes.append(ref_boxes)
            if 'sp' in augs:
                sp_image = SaltPepperNoise(image, 0.1)
                # print('sp_image:', sp_image.shape)
                aug_images.append(sp_image.cuda())
                aug_boxes.append(ref_boxes)
            if 'multi_sp' in augs:
                for i in range(1, 7):
                    sp_image = SaltPepperNoise(image, i * 0.05)
                    # print('multi sp_image:', sp_image.shape)
                    aug_images.append(sp_image.cuda())
                    aug_boxes.append(ref_boxes)
            if 'cut_out' in augs:
                cutout_image = cutout(image, ref_boxes, ref_labels, 2)
                # print('cutout_image:', cutout_image.shape)
                aug_images.append(cutout_image.cuda())
                aug_boxes.append(ref_boxes)
            if 'multi_cut_out' in augs:
                for i in range(1, 5):
                    cutout_image = cutout(image, ref_boxes, ref_labels, i)
                    # aug_images.append(cutout_image.cuda())
                    aug_boxes.append(ref_boxes)
            if 'multi_resize' in augs:
                for i in range(7, 10):
                    resize_image, resize_boxes = resize(image, ref_boxes, i * 0.1)
                    # aug_images.append(resize_image.cuda())
                    aug_boxes.append(resize_boxes)
            if 'larger_resize' in augs:
                resize_image, resize_boxes = resize(image, ref_boxes, 1.2)
                # aug_images.append(resize_image.cuda())
                aug_boxes.append(resize_boxes)
            if 'smaller_resize' in augs:
                resize_image, resize_boxes = resize(image, ref_boxes, 0.8)
                aug_images.append(resize_image.cuda())
                aug_boxes.append(resize_boxes)
            if 'rotation' in augs:
                rot_image, rot_boxes = rotate(image, ref_boxes, 5)
                # print('rot_image:', rot_image.shape)
                aug_images.append(rot_image.cuda())
                aug_boxes.append(rot_boxes)
            
            
            
            # aug_dir = 'debug_augmentations'
            # if os.path.exists(aug_dir):
            #     shutil.rmtree(aug_dir)
            # os.mkdir(aug_dir)

            outputs = []
            for idx11, aug_image in enumerate(aug_images):

                # aug_img_copy = copy.deepcopy(aug_image)
                # x = tensor_to_image(aug_img_copy)
                # x.save(f'{aug_dir}/aug_{idx11}.png')


                outputs.append(inference_image(aug_image, task_model, device=device)[0])


            consistency_aug = []
            mean_aug = []

            # pdb.set_trace()
            for output, aug_box, aug_image in zip(outputs, aug_boxes, aug_images):
                consistency_img = 1.0
                mean_img = []
                boxes, scores_cls, pm, labels, scores = output['boxes'], output['scores_cls'], output['prob_max'], \
                                                        output['labels'], output['scores']
                cls_corr = [0] * (num_cls)

                for s, l in zip(scores, labels):
                    cls_corr[l] = max(cls_corr[l], s.item())
                cls_corrs.append(cls_corr)
                
                # pdb.set_trace()
                # print(len(boxes), len(ref_boxes))

                if len(ref_boxes)==0:
                    if len(boxes)==0:
                        consistency_aug.append(1.0)
                        mean_aug.append(1.0)
                    else:
                        consistency_aug.append(0.0)
                        mean_aug.append(0.0)

                    continue


                if len(boxes) == 0:
                    consistency_aug.append(0.0)
                    mean_aug.append(0.0)
                    continue



                for ab, ref_score_cls, ref_pm, ref_score in zip(aug_box, ref_scores_cls, prob_max, ref_scores):
                    width = torch.min(ab[2], boxes[:, 2]) - torch.max(ab[0], boxes[:, 0])
                    height = torch.min(ab[3], boxes[:, 3]) - torch.max(ab[1], boxes[:, 1])
                    Aarea = (ab[2] - ab[0]) * (ab[3] - ab[1])
                    Barea = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
                    iner_area = width * height
                    iou = iner_area / (Aarea + Barea - iner_area)
                    iou[width < 0] = 0.0
                    iou[height < 0] = 0.0
                    p = ref_score_cls.cpu().numpy()
                    q = scores_cls[torch.argmax(iou)].cpu().numpy()
                    m = (p + q) / 2
                    js = 0.5 * scipy.stats.entropy(p, m) + 0.5 * scipy.stats.entropy(q, m)
                    if js < 0:
                        js = 0
                    # consistency_img.append(torch.abs(
                    #     torch.max(iou) + 0.5 * (1 - js) * (ref_pm + pm[torch.argmax(iou)]) - args.bp).item())
                    # pdb.set_trace()
                    # Fix Shazid
                    consistency_img = min(consistency_img, torch.abs(torch.max(iou) + 0.5 * (1 - js) * (ref_pm + pm[torch.argmax(iou)]) - 1.3).item())
                    mean_img.append(torch.abs(torch.max(iou) + 0.5 * (1 - js) * (ref_pm + pm[torch.argmax(iou)])).item())
                    
                # consistency_aug.append(np.mean(consistency_img))
                # Fix Shazid
                consistency_aug.append(consistency_img)
                mean_aug.append(np.mean(mean_img))
            
            
            # pdb.set_trace()
            consistency_all.append(np.mean(consistency_aug))
            mean_all.append(mean_aug)
            cls_corrs = np.mean(np.array(cls_corrs), axis=0)
            cls_all.append(cls_corrs)


    return consistency_all, cls_all



def AL_Selection(
    task_model,
    batch_imgs,
    budget=0.1,
    n_aug=6,
    num_cls =2,
    device='cuda'):


    ######################################

    # augs_all = ['flip', 'multi_ga', 'color_adjust', 'color_swap', 'multi_color_adjust', 'multi_sp', 'cut_out', 'multi_cut_out', 'rotation', 'ga', 'sp']
    augs_all = ['flip', 'color_adjust', 'rotation', 'ga', 'sp']

    augs = random.sample(augs_all, min(n_aug, len(augs_all)))

    # Convert batch_images into list of PIL images
    pil_images = []
    for img in batch_imgs:
        # Convert from [C,H,W] → [H,W,C]
        img_np = img.permute(1, 2, 0).cpu().numpy()
        img_np = (img_np * 255).clip(0, 255).astype(np.uint8)
        pil_images.append(Image.fromarray(img_np))


    # pdb.set_trace()
    uncertainty, _cls_corrs = get_uncertainty(task_model, pil_images, augs, num_cls,device)
    arg1 = np.argsort(np.array(uncertainty))
    cls_corrs_set = arg1[:int(batch_imgs.shape[0] * budget)]

    # pdb.set_trace()

    return cls_corrs_set

    # cls_corrs = [_cls_corrs[i] for i in cls_corrs_set]
    
    # labeled_loader = DataLoader(dataset_aug, batch_size=1, sampler=SubsetSequentialSampler(labeled_set),
    #                             num_workers=args.workers, pin_memory=True, collate_fn=utils.collate_fn)
    # tobe_labeled_set = cls_kldiv(labeled_loader, cls_corrs, budget_num, cycle)
    # # Update the labeled dataset and the unlabeled dataset, respectively
    # tobe_labeled_set = list(torch.tensor(subset)[arg][tobe_labeled_set].numpy())
    # labeled_set += tobe_labeled_set
    # unlabeled_set = list(set(indices) - set(labeled_set))



    ######################################


    # overall_scores = np.array(All_Image_Scores)
    # assert len(overall_scores) == batch_imgs.shape[0], "Mismatch in number of images and scores"


    # sorted_indices = np.argsort(overall_scores)[::-1]

    # new_ordered_indices = class_0_indices_sorted.copy()
    # for ii in sorted_indices:
    #     if ii not in class_0_indices_sorted:
    #         new_ordered_indices.append(ii)


    # top_indices = new_ordered_indices[:int(batch_size * budget)]

    # return top_indices



# Run the dummy
if __name__ == "__main__":
    dummy_model = DummyModel()
    dummy_loader = DummyLoader()
    augs = ['flip']
    num_cls = 2  # two classes (0 and 1)
    consistency_all, cls_all = get_uncertainty(dummy_model, dummy_loader, augs, num_cls)
    print("consistency_all:", consistency_all)
    print("cls_all:", cls_all)
