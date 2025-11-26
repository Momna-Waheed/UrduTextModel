import zipfile
import io
import os
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
import numpy as np



def resize_with_padding(img, target_size=(1600, 64), fill=255):
    """
    Resize an image while maintaining aspect ratio and pad to target size.
    Args:
        img: PIL.Image
        target_size: (width, height)
    Returns:
        Padded PIL.Image of size target_size
    """
    original_w, original_h = img.size
    target_w, target_h = target_size

    scale = min(target_w / original_w, target_h / original_h)
    new_w = int(original_w * scale)
    new_h = int(original_h * scale)

    img_resized = img.resize((new_w, new_h), Image.LANCZOS)

    # Create padded image
    new_img = Image.new("L", (target_w, target_h), color=fill)
    paste_x = (target_w - new_w) // 2
    paste_y = (target_h - new_h) // 2
    new_img.paste(img_resized, (paste_x, paste_y))

    return new_img


class UPTI2DatasetZip(Dataset):
    def __init__(self, img_zip_path, label_zip_path, split='train', resolution='medium',
                 tokenizer=None, img_size=(64, 1600), transform=None, script_types=None):
        assert split in ['train', 'test'], "Split must be 'train' or 'test'"
        self.split = split
        self.resolution = resolution
        self.tokenizer = tokenizer
        self.img_size = img_size
        self.transform = transform
        self.samples = []

        self.img_zip = zipfile.ZipFile(img_zip_path, 'r')
        self.lbl_zip = zipfile.ZipFile(label_zip_path, 'r')

        self._prepare_samples(script_types)

        self.base_transform = transforms.Compose([
            transforms.Grayscale(),
            transforms.Resize(img_size),
            transforms.ToTensor()
        ])

    def _prepare_samples(self, script_types=None):
        img_file_list = [f for f in self.img_zip.namelist()
                        if f.startswith(f"images/{self.split}/") and f.endswith('.png') and f"/{self.resolution}/" in f]

        label_file_list = set(self.lbl_zip.namelist())

        print(f"[DEBUG] Found {len(img_file_list)} .png images for split={self.split}, res={self.resolution}")

        count = 0
        for img_path in img_file_list:
            parts = img_path.split('/')
            if len(parts) < 6:
                print(f"[SKIP] Ignoring malformed path: {img_path}")
                continue

            # Example: images/train/99945/Jameel Noori Nastaleeq/medium/99945.png
            try:
                sample_id = parts[2]  # This is incorrect in your version
                script_type = parts[3]  # Also incorrect

                sample_id = parts[-1].replace('.png', '')
                script_type = parts[-3]
                #print(f"[DEBUG] Parsed -> ID: {sample_id}, Script: {script_type}, Path: {img_path}")

                label_path = f"groundtruth/{self.split}/{sample_id}.txt"
                if label_path not in label_file_list:
                    print(f"[SKIP] Label not found for sample_id={sample_id} → {label_path}")
                    continue

                self.samples.append((img_path, label_path))
                count += 1

            except Exception as e:
                print(f"[ERROR] Failed to parse {img_path}: {e}")
                continue

        print(f"[UPTI2DatasetZip] ✅ {count} {self.split} samples loaded from ZIP (res={self.resolution})")


    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, lbl_path = self.samples[idx]

        # --- Load image and convert to grayscale ---
        img_data = self.img_zip.read(img_path)
        image = Image.open(io.BytesIO(img_data)).convert("L")

        # --- Resize before TACo (paper: 1600x64) ---
        image = resize_with_padding(image, target_size=(1600, 64))


        # --- Apply TACo augmentation if provided ---
        if self.transform:
            image = self.transform(image)  # TACo expects PIL/NumPy, returns tensor
        else:
            image = transforms.ToTensor()(image)  # fallback

        # Ensure image shape is [1, 64, 1600]
        if image.ndim == 2:
            image = image.unsqueeze(0)

        # --- Load and encode label ---
        label_data = self.lbl_zip.read(lbl_path).decode('utf-8').strip()
        label_ids = self.tokenizer.encode(label_data)

        return image, torch.tensor(label_ids, dtype=torch.long), label_data



