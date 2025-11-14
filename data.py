import os
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset

import albumentations as A
from albumentations.pytorch import ToTensorV2

from torch.utils.data import DataLoader

from utils import loadData

dimension = 256

transform=A.Compose(
[
    A.Resize(dimension, dimension),
    A.HorizontalFlip(p=0.5),
    A.CLAHE(p=0.5),
    A.AdvancedBlur(p=0.5),
    A.RandomBrightnessContrast(brightness_limit=0.7, contrast_limit=0.7, p=0.5),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

to_tensor=A.Compose([A.Resize(dimension, dimension),
                     A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                     ToTensorV2()
                    ])

class DriveDataset(Dataset):
    
    def __init__(self, paths, scale_dataset):

        self.paths = paths
        self.n_samples = len(paths)*scale_dataset
        self.transform = transform
        self.scale = scale_dataset

    def __getitem__(self, idx):
        """ Reading image """

        original = idx % self.scale == 0
        index = idx//self.scale

        image = cv2.imread(self.paths[index][0], cv2.IMREAD_COLOR)

        """ Reading mask """
        mask = cv2.imread(self.paths[index][1], cv2.IMREAD_COLOR)
        mask = mask[:,:,[1, 2]]

        if not original:
            transformed = transform(image=image, mask=mask)
        else:
            transformed = to_tensor(image=image, mask=mask)
            
        return transformed['image'].type(torch.FloatTensor), transformed['mask'].type(torch.FloatTensor)

    def __len__(self):
        return self.n_samples

class DallysonDriveDataset(Dataset):

    def __init__(self, paths, scale_dataset):

        self.paths = paths
        self.n_samples = len(paths)*scale_dataset
        self.transform = transform
        self.scale = scale_dataset

    def __getitem__(self, idx):
        """ Reading image """

        original = idx % self.scale == 0
        index = idx//self.scale

        # print(self.images_path[index], self.masks_path[index])
        image = cv2.imread(self.paths[index][0], cv2.IMREAD_COLOR)
        # image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        # image = np.float32(image)
        # image = image/255.0 ## (512, 512, 3)
        # image = np.transpose(image, (2, 0, 1))  ## (3, 512, 512)
        # image = image.astype(np.float32)

        """ Reading mask """
        disc = cv2.imread(self.paths[index][1], cv2.IMREAD_GRAYSCALE)

        _, disc = cv2.threshold(disc,127,255,cv2.THRESH_BINARY)

        disc = disc.astype(np.float64)

        disc /= 255
        
        cup = cv2.imread(self.paths[index][2], cv2.IMREAD_GRAYSCALE)

        _, cup = cv2.threshold(cup,127,255,cv2.THRESH_BINARY)

        cup = cup.astype(np.float64)

        cup /= 255

        # if disc.shape == cup.shape:
        #     fundo = np.zeros(disc.shape)
        mask = cup + disc
        # mask = np.float32(mask)
        # mask = mask/255.0 ## (512, 512, 3)
        # disc = np.expand_dims(disc, axis=2)
        # cup = np.expand_dims(cup, axis=2)
        # fundo = np.expand_dims(fundo, axis=2)
        # mask = np.concatenate([fundo, disc, cup], axis=2)

        # mask = mask/255

        # print(f"Image shape = {image.shape}\tMask shape = {mask.shape}")

        if not original:
            transformed = transform(image=image, mask=mask)
        else:
            transformed = to_tensor(image=image, mask=mask)
            
        return transformed['image'].type(torch.FloatTensor), transformed['mask'].type(torch.FloatTensor)


    def __len__(self):
        return self.n_samples

class ClassifyDataset(Dataset):

    def __init__(self, paths, scale_dataset):

        self.paths = paths
        self.n_samples = len(paths)*scale_dataset
        self.transform = transform
        self.scale = scale_dataset

    def __getitem__(self, idx):
        """ Reading image """

        original = idx % self.scale == 0
        index = idx//self.scale

        filename = f"E:/SGMD{self.paths[index][0]}"

        image = cv2.imread(filename, cv2.IMREAD_COLOR)

        label = float(self.paths[index][1])

        if not original:
            transformed = transform(image=image)
        else:
            transformed = to_tensor(image=image)
            
        return transformed['image'].type(torch.FloatTensor), torch.tensor(label)

    def __len__(self):
        return self.n_samples

if __name__ == '__main__':

    if os.name == 'posix':
        base = "/backup/thiago.freire/Dataset/"
    else:
        base = "C:\\Projetos\\Datasets\\thiago.freire\\SMGD\\"
        
    refuge = f"{base}REFUGE/other"
    origa = f"{base}ORIGA/"

    origa_paths, refuge_paths = loadData(Refuge_path=refuge, Origa_path=origa)
    base = np.concatenate([origa_paths, refuge_paths], axis=0)
    
    dataset = DriveDataset(base, 1)

    print(len(dataset))
 
    # dataset = ClassifyDataset(sgmd, 5)

    train_loader = DataLoader(
                dataset=dataset,
                batch_size=10,
                shuffle=True,
                num_workers=2
            )

    for x, y in train_loader:
        print(f"X com shape = {x.shape}")
        print(f"Y com shape = {y.shape}")

        total = torch.concatenate([x,y.transpose(1,3)], dim=1)

        y1 = total[:,3:5,:,:]

        print(f"Total com shape = {total.shape}")

        print(f"Y1 com shape = {y1.shape}")

        y1_sum = torch.sum(y1, dim=3)

        y2_sum = torch.sum(y1, dim=2)

        print(f"Y_sum com shape = {y1_sum.shape}")
        print(f"Y_sum com shape = {y2_sum.shape}")

        y1_max, _ = y1_sum.max(dim=2)
        y2_max, _ = y2_sum.max(dim=2)

        print(f"Y_max com shape = {y1_max.shape}")
        print(f"Y_max com shape = {y2_max.shape}")

        print(y1_max)
        print(y2_max)
        y1 = y1_max[:,1]/y1_max[:,0]
        y2 = y2_max[:,1]/y2_max[:,0]
        y_all = torch.concatenate([y1.unsqueeze(1), y2.unsqueeze(1)], dim=1)
        print(y1)
        print(y2)
        print(y_all)
        # break