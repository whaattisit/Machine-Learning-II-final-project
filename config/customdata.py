from torch.utils.data import Dataset
import numpy as np
import pandas as pd


class FilesDataset(Dataset):
    def __init__(self, file, data):
        self.data = pd.readcsv(file)
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        return self.data.loc[idx]