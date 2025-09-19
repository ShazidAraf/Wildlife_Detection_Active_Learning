import os
import cv2
import math
import json
import uuid
from matplotlib.pyplot import draw
import numpy as np
from typing import List, Tuple
import pdb
from pathlib import Path

import os
import cv2
import math
import uuid
import numpy as np
from typing import List, Tuple
from utils.plots import output_to_target, plot_images, plot_val_study
import torch
import copy
import shutil
import random
from tqdm import tqdm




def get_bg_image_list(image_dir, label_dir):
    image_files = {os.path.splitext(f)[0] for f in os.listdir(image_dir) if os.path.isfile(os.path.join(image_dir, f))}
    label_files = {os.path.splitext(f)[0] for f in os.listdir(label_dir) if os.path.isfile(os.path.join(label_dir, f))}
    bg_image_list = image_files - label_files
    bg_image_list = sorted(list(bg_image_list))
    return bg_image_list

def increase_contrast(image, alpha=2, beta=100):
    """
    Increase the contrast of the image.
    :param image: Input image.
    :param alpha: Contrast control (1.0-3.0).
    :param beta: Brightness control (0-100).
    :return: Image with increased contrast.
    """
    return cv2.convertScaleAbs(image, alpha=alpha, beta=beta)

def get_non_yellow_green_mask(image):
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lower_yellow_green = np.array([25, 40, 40])
    upper_yellow_green = np.array([85, 255, 255])
    yellow_green_mask = cv2.inRange(hsv_image, lower_yellow_green, upper_yellow_green)
    return cv2.bitwise_not(yellow_green_mask)



class Augmentation_Module:
    def __init__(self, data_dir: str):


        self.image_dir = os.path.join(data_dir, "images")
        self.label_dir = os.path.join(data_dir, "labels")
        self.crop_dir = os.path.join(data_dir, "cropped_images")

        self.class_0_dir = os.path.join(self.crop_dir, "class_0")
        self.class_1_dir = os.path.join(self.crop_dir, "class_1")

        os.makedirs(self.class_0_dir, exist_ok=True)
        os.makedirs(self.class_1_dir, exist_ok=True)

        self.used_background = []



    def save_cropped_images(self,image,yolo_ann):


        """
        Save cropped images based on YOLO annotations.
        :param image: Input image.
        :param yolo_ann: YOLO annotations.
        :param output_dir: Directory to save cropped images.
        """

        k0 = len(os.listdir(self.class_0_dir))
        k1 = len(os.listdir(self.class_1_dir))

        for i, ann in enumerate(yolo_ann):
            det_cls, x_center, y_center, width, height = ann
            x1 = int((x_center - width / 2) * image.shape[1])
            y1 = int((y_center - height / 2) * image.shape[0])
            x2 = int((x_center + width / 2) * image.shape[1])
            y2 = int((y_center + height / 2) * image.shape[0])
            cropped_image = image[y1:y2, x1:x2]

            if det_cls==0:
                cv2.imwrite(os.path.join(self.class_0_dir, f"{k0}_{i}.png"), cropped_image)

            if det_cls==1:
                cv2.imwrite(os.path.join(self.class_1_dir, f"{k1}_{i}.png"), cropped_image)

            # pdb.set_trace()


    def generate_new_images(self,n_crops: int = 5,
                            n_aug: int = 5, round=None,draw=False):

        crop_files_0 = [os.path.join(self.class_0_dir, f) for f in os.listdir(self.class_0_dir) if f.endswith('.png')]
        crop_files_1 = [os.path.join(self.class_1_dir, f) for f in os.listdir(self.class_1_dir) if f.endswith('.png')]


        # crop_files = crop_files_0 + crop_files_1
        # class_ids = [0] * len(crop_files_0) + [1] * len(crop_files_1)

        crop_files = crop_files_0
        class_ids = [0] * len(crop_files_0)

        crop_pairs = list(zip(crop_files, class_ids))

        bg_image_list_all = get_bg_image_list(self.image_dir, self.label_dir)
        bg_image_list_filtered = [x1 for x1 in bg_image_list_all if x1 not in self.used_background]
        bg_image_list = random.sample(bg_image_list_filtered, min(n_aug, len(bg_image_list_filtered)))

        if len(bg_image_list)==0 or len(crop_files)==0:
            return



        for image_name in bg_image_list:

            self.used_background.append(image_name)

            image_path = os.path.join(self.image_dir, f'{image_name}.jpg')
            image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)

            loc = np.where(image[:,:,0]==0)
            ratio = len(loc[0]) / (image.shape[0] * image.shape[1])

            
            if ratio > 0.15:
                # pdb.set_trace()
                print(f"Too much corrupted image (0 pixel): {image_path}")
                continue


            if image is None:
                print(f"Failed to read image: {image_path}")
                continue

            height, width, _ = image.shape
            image_clone = image.copy()

            # Get mask of colorful regions (non-yellow-green)
            colorful_mask = get_non_yellow_green_mask(image)

            mask = np.zeros_like(colorful_mask)
            h, w = mask.shape
            mask[int(0.15 * h):int(0.85 * h), int(0.15 * w):int(0.85 * w)] = 1
            # cv2.imwrite('colorful_mask_init.png', colorful_mask)
            colorful_mask = colorful_mask * mask
            # cv2.imwrite('colorful_mask_final.png', colorful_mask)

            
            ys, xs = np.where(colorful_mask == 255)
            coords = list(zip(xs, ys))
            if len(coords) == 0:
                print(f"No colorful area in image: {image_name}")
                continue

            label_save_path = os.path.join(self.label_dir, f'{image_name}_aug_{round}.txt')
            selected_crops = random.sample(crop_pairs, min(n_crops, len(coords), len(crop_pairs)))
            
            # Sample coordinates such that each is at least distance d from the others
            def sample_coords_with_distance(coords, n, d):
                selected = []
                coords = coords.copy()
                random.shuffle(coords)
                for coord in coords:
                    if len(selected) == n:
                        break
                    if all(math.hypot(coord[0]-s[0], coord[1]-s[1]) >= d for s in selected):
                        selected.append(coord)
                return selected

            d = 70  # Minimum distance between sampled coordinates (adjust as needed)
            selected_coords = sample_coords_with_distance(coords, len(selected_crops), d)
            if len(selected_coords) < len(selected_crops):
                print(f"Could not find enough coords with distance {d} in image: {image_name}")
                continue

            
            for coord, crop_file in zip(selected_coords, selected_crops):
                patch = cv2.imread(crop_file[0], cv2.IMREAD_UNCHANGED)
                if patch is None:
                    continue

                patch_height, patch_width, _ = patch.shape
                mask_patch = 255 * np.ones(patch.shape, patch.dtype)

                x = coord[0] - patch_width // 2
                y = coord[1] - patch_height // 2

                # Skip if the patch doesn't fit in the image
                if x < 0 or y < 0 or x + patch_width > width-1 or y + patch_height > height-1:
                    continue

                center = (coord[0], coord[1])
                try:
                    image_clone = cv2.seamlessClone(patch, image_clone, mask_patch, center, cv2.NORMAL_CLONE)
                except:
                    continue

                # YOLO label
                x_center = (x + patch_width / 2) / width
                y_center = (y + patch_height / 2) / height
                bbox_width = patch_width / width
                bbox_height = patch_height / height
                with open(label_save_path, 'w') as label_file:
                    label_file.write(f"{crop_file[1]} {x_center} {y_center} {bbox_width} {bbox_height}\n")


                if draw:
                    x = coord[0] - patch_width // 2
                    y = coord[1] - patch_height // 2
                    cv2.rectangle(image_clone, (x, y), (x + patch_width, y + patch_height), (0, 255, 0), 2)

            image_save_path = os.path.join(self.image_dir, f'{image_name}_aug_{round}.jpg')
            cv2.imwrite(image_save_path, image_clone)
            # pdb.set_trace()


if __name__ == "__main__":


    aug = Augmentation_Module(data_dir="labelled_pool")

    # for i in range(20):
    #     x = os.listdir('labelled_pool/labels')
    #     f_name = random.choice(x)

    #     img = cv2.imread(os.path.join('labelled_pool/images', f_name.replace('.txt', '.jpg')))
    #     with open(os.path.join('labelled_pool/labels', f_name), 'r') as f:
    #         yolo_ann = [list(map(float, line.strip().split())) for line in f if line.strip()]
    #     # pdb.set_trace()
    #     aug.save_cropped_images(img, yolo_ann)
    # pdb.set_trace()
    aug.generate_new_images(n_crops=5, n_aug=5, round=0,draw=True)



