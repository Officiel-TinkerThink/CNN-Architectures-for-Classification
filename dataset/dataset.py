import pandas as pd
from torch.utils.data.dataset import Dataset
from PIL import Image
import os
from torchvision import transforms
import torch

class Transform:
    def __init__(self, is_validation=False, resize=256, crop_size=227, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
        self.is_validation = is_validation
        self.transform = transforms.Compose([
            transforms.Resize(resize),          # resize smaller side to 256
            transforms.RandomCrop(crop_size) if not self.is_validation else transforms.CenterCrop(crop_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean,
                        std=std),
        ])

    def __call__(self, img):
        return self.transform(img)


class ImageNetDataset(Dataset):
    def __init__(self, csv_path, root_dir, noise_level='noisy_labels_0', transform=None, is_validation=False):
        self.data = pd.read_csv(csv_path)
        self.data = self.data[self.data['is_valid'] == is_validation] # train or val
        self.root_dir = root_dir
        self.noise_level = 'noisy_labels_0' if is_validation else noise_level
        self.transform = transform

        # build mapping class name -> index
        classes = sorted(self.data[self.noise_level].unique())
        self.class_to_idx = {cls:i for i, cls in enumerate(classes)}

    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_path = os.path.join(self.root_dir, row['path'])
        label = row[self.noise_level]
        label_idx = self.class_to_idx[label]
        label_idx = torch.tensor(label_idx, dtype=torch.long)
        img = Image.open(img_path).convert('RGB')
        if self.transform:
          img = self.transform(img)

        return img, label_idx


