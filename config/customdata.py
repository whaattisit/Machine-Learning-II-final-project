from torch.utils.data import Dataset

class FilesDataset(Dataset):
    def __init__(self, file, data):
        self.data = pd.readcsv(file)
    def __len__(self):

    def __getitem__(self):