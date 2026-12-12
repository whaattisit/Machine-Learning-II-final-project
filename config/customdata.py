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
        self.cleaning()
        self.checkna()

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
        }

    def cleaning(self):
        self.data['file_name'] = self.data['file_name'].str.lower()
        self.data['file_name'] = self.data['file_name'].str.rsplit('.', n=1, expand=True)[0] 

        # adding new feature
        pos = self.data.columns.get_loc('file_name') + 1
        self.data.insert(pos, 'digits', self.data['file_name'].str.findall(r'\d+'))

        # cleaning from digits and signs
        pattern = r'[\d\-–—_()\[\]{}<>"\'«»“”„,.]'
        self.data['file_name'] = (self.data['file_name']
            .str.replace(pattern, '', regex=True)
            .str.replace(r'\s+', ' ', regex=True)
            .str.strip()
        )

        # dropping needless columns
        needless = ['id', 'source', 'contributor', 'has_date', 'has_number', 'labeled_by_1', 'labeled_by_2', 'label']
        self.data = self.data.drop(needless, axis=1, errors='ignore')

        # changing order of dataset
        col = self.data.pop('original_folder')
        self.data.insert(len(self.data.columns), 'original_folder', col) # our "label"

    def translit_to_english(self):
        self.data['language'] = np.where(
            self.data['language'] == 'translit',
            'en',
            self.data['language']
        )

    def sampling_condition(self, condition : str, feature : str,  frac : float | np.number | None = None, inplace : bool | None = None, random_state : int | None = None):
        # By default frac is 0.25
        cond = self.data[self.data[feature].str.contains(condition)]
        if frac:
            sample = cond.sample(frac=frac, random_state=random_state)
        else:
            sample = cond.sample(frac=0.25, random_state=random_state)
        
        if inplace:
            self.data = self.data[self.data[feature].str.contains(condition) == False] # cleaning from condition
            self.data = pd.concat([self.data, sample], axis=0).sample(frac=1, random_state=random_state).reset_index(drop=True)
        else:
            self_data = self.data[self.data[feature].str.contains(condition) == False] # cleaning from condition
            self_data = pd.concat([self_data, sample], axis=0).sample(frac=1, random_state=random_state).reset_index(drop=True)           
            return self_data                                                                                             

    def checkna(self):
        if not (self.data.isna().any().any()):
            print("No missing values")
        else:
            print(f"Missing values in: \n{self.data.isna().any()}")