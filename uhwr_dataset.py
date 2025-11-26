from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import torch
import os

class UHWRDataset(Dataset):
    def __init__(self, label_file, img_dir, tokenizer, img_size=(64, 1600), transform=None):
        with open(label_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        self.samples = [(line.strip().split()[0], ' '.join(line.strip().split()[1:])) for line in lines]
        self.img_dir = img_dir
        self.tokenizer = tokenizer
        self.img_size = img_size
        self.base_transform = transforms.Compose([
            transforms.Grayscale(),
            transforms.Resize(img_size)
        ])
        self.extra_transform = transform  # e.g. TACo
        self.to_tensor = transforms.ToTensor()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_name, label = self.samples[idx]
        img_path = os.path.join(self.img_dir, img_name)
        image = Image.open(img_path).convert("RGB")  # in case of RGBA or other formats

        # Apply base resizing
        image = self.base_transform(image)

        # Optional TACo or other corruption
        if self.extra_transform:
            image = self.extra_transform(image)

        # Final tensor conversion
        if not isinstance(image, torch.Tensor):
            image = self.to_tensor(image)

        label_ids = self.tokenizer.encode(label)
        return image, torch.tensor(label_ids, dtype=torch.long), label
