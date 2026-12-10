# Machine-Learning-final-project

## Myrzkassymov Azizkhan, Batyrbayeva Balzhan, Bakhtygereyeva Anel

### Instruction

To train model you need to use packages from requirements.txt 

#### For Mac
To use virtual environment 
```bash
cd Machine-Learning-II-final-project
python -m venv .venv
source .venv/scripts/activate
```

#### For Windows
To use virtual environment 
```bash
cd Machine-Learning-II-final-project
python -m venv .venv
source .venv/scripts/activate
```

#### To install everything
```bash
pip install -r requirements.txt
```

Note that you should have latest version of pip installed

Also you will need pytorch for this, but you should install it from official pytorch site manually.

### Datasets
Datasets must be downloaded locally, I will text link later

## Architecture

The proposed architecture is described in the report; here we will attempt to describe the clustering. The model will output embeddings of file names. These embeddings will be clustered, but names alone will not be enough, so additional data about the file is also needed - the date of creation, whether there are any numbers in the file, and so on.
Model most likely will be Sentence-Transformers from Hugging-Face library. We are going to fine-tune it according to our data.