from torch.utils.data import Dataset
import numpy as np
import pandas as pd


class FilesDataset(Dataset):
    def __init__(self, file : str | None = None, frame : pd.DataFrame | None = None):
        if file is not None:
            self.data = pd.read_csv(file)
        elif frame is not None:
            self.data = frame.copy()
        else: 
            raise ValueError('Provide csv of file or dataframe')
        self.labels = self.data['label'].reset_index(drop=True)
        self.cleaning()

    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, idx):
        row = self.data.iloc[idx]

        return {
            'file_name' : row['file_name'],
            'digits' : row['digits'],
            'original_folder' : row['original_folder'],
            'extension' : row['extension'],
            'name_length' : row['name_length'],
            'language' : row['language'], # probably needless
            'label' : self.labels.iloc[idx]
        }

    def cleaning(self):
        self.data['file_name'] = self.data['file_name'].str.lower()
        self.data['file_name'] = self.data['file_name'].str.rsplit('.', n=1, expand=True)[0] 

        pos = self.data.columns.get_loc('file_name') + 1
        self.data.insert(pos, 'digits', self.data['file_name'].str.findall(r'\d+'))

        pattern = r'[\d\-–—_()\[\]{}<>"\'«»“”„,.]'
        self.data['file_name'] = (self.data['file_name']
            .str.replace(pattern, '', regex=True)
            .str.replace(r'\s+', ' ', regex=True)
            .str.strip()
        )

        needless = ['id', 'source', 'contributor', 'has_date', 'has_number', 'labeled_by_1', 'labeled_by_2', 'label']
        self.data = self.data.drop(needless, axis=1, errors='ignore')

        col = self.data.pop('original_folder')
        self.data.insert(len(self.data.columns), 'original_folder', col) # our "label"

    def checkna(self):
        if not (self.data.isna().any().any()):
            print("No missing values")
        else:
            print(f"Missing values in: \n{self.data.isna().any()}")