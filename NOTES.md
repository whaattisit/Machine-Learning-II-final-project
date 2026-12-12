**Data-cleaning experiments** -- see if model's perfomance better or worse if we use language as feature. Also we need to post-hoc analyze if we keep "filename_extension" format in clean data, whether it will be bad for perfomance, or not.

**OCR** -- Because of opening of empty file names, we should train model to make embeddings of documents contents as well. Because there's not enough information for it to judge when there's only digits or numbers. It might make pretty bad embeddings for folders with names "lab3", "lab4", especially if trained without document contents.
For now, we will delete rows with empty file names. But we should collect another data, and modify our custom data set file, to have another variable -- contents.

We are going to use SentenceBert.

