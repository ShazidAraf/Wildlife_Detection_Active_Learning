import torch
import torchvision.transforms.functional as TF
import torchvision.transforms as T
import random


def hflip_boxes(boxes, img_width):
    flipped = boxes.clone()
    flipped[:, [0, 2]] = img_width - boxes[:, [2, 0]]
    return flipped

def vflip_boxes(boxes, img_height):
    flipped = boxes.clone()
    flipped[:, [1, 3]] = img_height - boxes[:, [3, 1]]
    return flipped

def rotate(image, boxes, angle):
    """
    Rotate image and bounding boxes by any angle (degrees).
    Boxes are [x1, y1, x2, y2] in pixel coordinates.
    """
    H, W = image.shape[1:]
    rotated_img = TF.rotate(image, -angle)

    # Convert angle to radians
    theta = torch.tensor(angle * torch.pi / 180)
    cos_theta = torch.cos(theta)
    sin_theta = torch.sin(theta)

    # Image center
    cx, cy = W / 2, H / 2

    rotated_boxes = boxes.clone()
    for i in range(boxes.shape[0]):
        x1, y1, x2, y2 = boxes[i]
        # Get box center
        bx = (x1 + x2) / 2
        by = (y1 + y2) / 2
        bw = x2 - x1
        bh = y2 - y1

        # Shift to origin, rotate, shift back
        bx_new = cos_theta * (bx - cx) - sin_theta * (by - cy) + cx
        by_new = sin_theta * (bx - cx) + cos_theta * (by - cy) + cy

        # Update box
        rotated_boxes[i, 0] = bx_new - bw / 2
        rotated_boxes[i, 1] = by_new - bh / 2
        rotated_boxes[i, 2] = bx_new + bw / 2
        rotated_boxes[i, 3] = by_new + bh / 2

    return rotated_img, rotated_boxes

def scale(image, boxes, scale_factor=0.9):
    _, H, W = image.shape
    new_H = int(H * scale_factor)
    new_W = int(W * scale_factor)
    image_scaled = TF.resize(image, (new_H, new_W))
    image_scaled = TF.center_crop(image_scaled, (H, W))  # pad to original size

    boxes_scaled = boxes * scale_factor
    pad_h = (H - new_H) // 2
    pad_w = (W - new_W) // 2
    boxes_scaled[:, [0, 2]] += pad_w
    boxes_scaled[:, [1, 3]] += pad_h
    return image_scaled, boxes_scaled

def translate(image, boxes, shift_x=10, shift_y=10):
    _, H, W = image.shape
    image_translated = TF.affine(image, angle=0, translate=[shift_x, shift_y], scale=1.0, shear=[0, 0])
    boxes_translated = boxes.clone()
    boxes_translated[:, [0, 2]] += shift_x
    boxes_translated[:, [1, 3]] += shift_y
    return image_translated, boxes_translated
