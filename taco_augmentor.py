import numpy as np
import torch
from PIL import Image
import random
from torchvision import transforms

class TACoAugmentor:
    def __init__(self, tile_width=16, corruption_prob=0.3, num_tiles_range=(2, 4), return_tensor=True):
        self.tile_width = tile_width
        self.corruption_prob = corruption_prob
        self.num_tiles_range = num_tiles_range
        self.return_tensor = return_tensor

    def __call__(self, img):
        if isinstance(img, torch.Tensor):
            img = img.squeeze().cpu().numpy() * 255
            img = img.astype(np.uint8)
        elif isinstance(img, Image.Image):
            img = np.array(img.convert('L'))

        h, w = img.shape

        corrupted_img = img.copy()
        num_tiles = random.randint(*self.num_tiles_range)

        for _ in range(num_tiles):
            if random.random() < self.corruption_prob:
                x_start = random.randint(0, w - self.tile_width)
                x_end = x_start + self.tile_width

                noise = np.random.randint(0, 256, size=(h, self.tile_width), dtype=np.uint8)
                corrupted_img[:, x_start:x_end] = noise

        # Convert back
        if self.return_tensor:
            return transforms.ToTensor()(corrupted_img)
        else:
            return Image.fromarray(corrupted_img)
