import os
import torch
import numpy as np
from torch.utils.data import Dataset
# Removed unused imports: DataLoader, transforms

class TestDataLoader(Dataset):
    """
    Simplified Custom Dataset for loading 224x224 grayscale pixel data from .txt files
    and preparing it as a 3-channel NumPy array for the PyTorch transforms pipeline.
    """

    def __init__(self, data_dir, transform=None, img_size=224):
        self.data_dir = data_dir
        self.transform = transform
        self.IMG_SIZE = img_size
        self.NUM_CHANNELS_OUT = 3

        # --- 1. File Path and Label Setup (Unchanged) ---
        
        # Build lists of all file paths
        normal_dir = os.path.join(data_dir, 'NORMAL')
        pneumonia_dir = os.path.join(data_dir, 'PNEUMONIA')
        
        self.normal_files = [os.path.join(normal_dir, f) for f in os.listdir(normal_dir) if f.endswith('.txt')]
        self.pneumonia_files = [os.path.join(pneumonia_dir, f) for f in os.listdir(pneumonia_dir) if f.endswith('.txt')]

        self.all_files = self.normal_files + self.pneumonia_files
        self.labels = [0] * len(self.normal_files) + [1] * len(self.pneumonia_files)


    def __len__(self):
        return len(self.all_files)

    def _load_and_process_txt(self, img_path):
        """Loads and reshapes the grayscale data from the TXT file."""
        expected_pixels = self.IMG_SIZE * self.IMG_SIZE
        
        try:
            data = np.loadtxt(img_path, dtype=np.float32).flatten() / 255.0
        except Exception as e:
            raise RuntimeError(f"Failed to load or parse TXT file {img_path}: {e}")

        if data.size != expected_pixels:
            raise ValueError(f"File {img_path} has incorrect number of pixels: {data.size}. Expected: {expected_pixels}")

        grayscale_image = data.reshape(self.IMG_SIZE, self.IMG_SIZE)
        rgb_image = np.repeat(grayscale_image[..., None], self.NUM_CHANNELS_OUT, axis=2)
        
        return rgb_image

    def __getitem__(self, idx):
        img_path = self.all_files[idx]
        label = self.labels[idx]
        image_data = self._load_and_process_txt(img_path)
        if self.transform:
            image_tensor = self.transform(image_data)
        else:
            image_tensor = torch.from_numpy(image_data).permute(2, 0, 1)
        label_tensor = torch.tensor(label, dtype=torch.long)

        return image_tensor, label_tensor