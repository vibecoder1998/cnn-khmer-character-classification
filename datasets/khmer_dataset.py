import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from training.utils import class_idx



class KhmerCharacterDataset(Dataset):
    def __init__(self, path):
        data = pd.read_csv(path, header=None, keep_default_na=False)
        x = data.iloc[:, 1:].to_numpy()
        labels = data.iloc[:, 0]
        labels = list(labels)
        y = np.array([class_idx[_] for _ in labels])
        self.x = x
        self.y = y

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        xi = torch.tensor(self.x[idx], dtype=torch.float32)
        yi = torch.tensor(self.y[idx], dtype=torch.long)
        return xi, yi
