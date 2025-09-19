import torch
import torch.nn as nn
import torch.optim as optim
import os
import re
from collections import defaultdict
from PIL import Image, ImageDraw, ImageFont
import pdb


def get_trainable_status(model):
    """
    Returns a summary of trainable parameters.
    
    Returns:
        dict: {'total': X, 'trainable': Y, 'frozen': Z}
    """
    total = sum(1 for _ in model.parameters())
    trainable = sum(1 for p in model.parameters() if p.requires_grad)
    return {
        'total': total,
        'trainable': trainable,
        'frozen': total - trainable
    }

def set_model_trainable(model, trainable=True):
    for param in model.parameters():
        param.requires_grad = trainable
    print(f"All parameters set to requires_grad={trainable}")
    return model




def merge_batches(img_dir, font_size=40, line_width=10):
    """
    Horizontally merges Pred, AL, and GT images per batch with text labels and partition lines,
    saves the merged image in the same folder, and deletes original files.

    Args:
        img_dir (str): Directory containing images like Pred_batch_i.jpg, AL_batch_i.jpg, GT_batch_i.jpg
        font_size (int): Size of the label font
        line_width (int): Width of the vertical partition line
    """
    img_dir = str(img_dir)

    pattern = re.compile(r"(Pred|AL|GT)_batch_(\d+)\.jpg")
    batch_files = defaultdict(dict)

    # pdb.set_trace()

    for fname in os.listdir(img_dir):
        match = pattern.match(fname)
        if match:
            prefix, idx = match.groups()
            batch_files[int(idx)][prefix] = fname

    # pdb.set_trace()
    font = ImageFont.load_default()

    for idx, files in sorted(batch_files.items()):
        images, labels = [], []
        for key in ["Pred", "AL", "GT"]:
            if key in files:
                img = Image.open(os.path.join(img_dir, files[key]))
                images.append(img)
                labels.append(key)

        if not images:
            continue

        # Dimensions
        widths, heights = zip(*(i.size for i in images))
        label_height = font_size + 10
        total_width = sum(widths) + line_width * (len(images) - 1)
        max_height = max(heights) + label_height

        # New canvas
        merged_img = Image.new("RGB", (total_width, max_height), color=(255, 255, 255))
        draw = ImageDraw.Draw(merged_img)

        x_offset = 0
        for i, (img, label) in enumerate(zip(images, labels)):
            # Label
            text_width = draw.textlength(label, font=font)
            text_x = x_offset + (img.width - text_width) // 2
            draw.text((text_x, 25), label, fill=(0, 0, 0), font=font)

            # Image
            merged_img.paste(img, (x_offset, label_height))

            # Draw vertical partition line (except after last image)
            if i < len(images) - 1:
                line_x = x_offset + img.width
                draw.line([(line_x, 0), (line_x, max_height)], fill=(255, 0, 0), width=line_width)

            x_offset += img.width + line_width

        # Save merged

        
        out_name = f"Merged_batch_{idx}.jpg"
        merged_img.save(os.path.join(img_dir, out_name))
        # print(f"[✔] Saved {out_name}")

        # Delete originals
        for key in ["Pred", "AL", "GT"]:
            if key in files:
                os.remove(os.path.join(img_dir, files[key]))
                # print(f"[✘] Deleted {files[key]}")

    # pdb.set_trace()
