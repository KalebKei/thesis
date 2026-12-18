# Kaleb Keichel's Master's Thesis: Exploration of DVS Data Representations With Haar Wavelet Integrated SNNs
This is the code implementation of Kaleb Keichel's thesis, **Exploration of DVS Data Representations With Haar Wavelet Integrated SNNs**. This README serves as a summary of how to run the relevant commands relating to the work explored in the thesis 
*Important note*
There exists some files that went unused within the thesis implementation. This is due to the various avenues explored through experimentation, and such encodings, datasets, and architectures were left as is for suggestions for future work.

## Thesis Abstract
Event vision aims to reduce computational complexity and energy consumption while maintaining classification accuracy. Existing studies have independently explored performance impact relating to data transformations and model architectures, including Haar wavelet-based models. Few have examined how encoding-architecture pairings affect performance across different use cases and data types. In this thesis, we address this gap by comparing the effects of different data representations across selected model architectures. The representations examined include conventional approaches, such as spike trains, event binning, and voxel grids, alongside discrete cosine transform (DCT) encodings. Using a streamlined training and evaluation pipeline, we demonstrate that the effects of data representations on performance vary across model architectures. These differences make certain pairings more suitable for applications, especially when considering final classification accuracy, early-exit accuracy, and per-layer spike rates. For DVSGesture, integrated Haar wavelet architectures paired with DCT encodings achieved higher classification accuracy and lower spike rates, while conventional binning improved early-exit accuracy. For N-MNIST, front-end Haar wavelet models paired with event binning achieved better early-exit and final accuracy, while integrated Haar wavelet models yielded lower per-layer spike rates. These findings highlight the importance of selecting encoding–architecture pairings based on application requirements.
 
## Directory and Stuctural Overview
The main concepts of this thesis are subdivided into each directory. For example, all Datasets are stored in their respective folder in the Datasets directory. Each encoding transform is defined and can be showcased in the encodings directory. Logs are stored in the log directory based on their relevant issue. Each model is defined in the Models directory. The plots directory details relevant training and testing plots. The SAVEDFINALWEIGHTS dircetory includes the weights and dictionary for each model discussed in the thesis implementation. Finally, the Training directory details relevant training files, including per dataset implementation, broad encoding-archiecture implementations, and also plotting scripts.

## Environment Setup
This repo heavily uses Python, specifically, anaconda, but the setup will remain simplified.
`
Python Version == 3.10.12
`

The required packages can be found in the requirements.txt file. Install packages with:

```shell
pip install -r requirements.txt
```


From there, all scripts can be run, as all utilize the same environment.

## Runable Scripts per Directory

### Encodings
The encoding implementations are defined per dataset, due to the change in sensor size. Each datasets' implementation can be found in their respective encoding file, with these being directly utilized throughout the rest of the project. There are also showcase encoding files, which are intended to showcase the encoding on the dataset by plotting relevant information. To showcase encodings:
```shell
conda activate [environment]
python showcase_encodingsNMNIST.py [encoding, indexed 0-4] [-d debug] [-p plot]
```

### Models
The only file that can be ran in this directory is the model_compare.py, which is intended to compare trainable parameters across datasets. The script is as follows:
```shell
conda activate [environment]
python model_compare.py [dataset, indexed 0-1]
```
All other files are the definition of specific model architectures, which are utilized throughout the broader repo.

### Training
This is the most dense of the directories, as this includes the meat and bones of each implementation for both training and validation. Generally speaking, the files are seperated into four sections:
- Single architecture-encoding pair training run
- All encodings across single architecture training shell scriptss / variable encodings across variable architecture training shell scripts
- Validation scripts
- Plotting scripts

Each dataset implementation has a designated training file. This is intended for a single architecture-encoding pair. A sample run is as follows:
```shell
conda activate [environment]
python trainDVSGESTURE.py [encoding] [model] [epochs] [-various additional flags]
```
Where the encoding and model flag is indexed from 0. Epochs is configurable. From there, the various additional flags include: resuming training functionality, GPU implementation, plotting, debug. etc. Running the `--help` or `-h` flag will describe each flag/parameter in detail.
To validate pretrained models, use a validate script as such:
```shell
conda activate [environment]
python validateNMNIST.py [encoding] [model] [model_filename] [model_hist_filename] [-various additional flags]
```
This script will run a validation run using the test set of whichever dataset was utilized, and can be configured highly using relevant flags. As per the last script, these can be found by running the `--help` or `-h` command.

To plot the history of an architecture-encoding pair, use plot_hist.py:
```shell
conda activate [environment]
python plot_hist.py [dataset] [encoding] [model] [model_hist_filename]
```

To chart the history into a configurable table, the chart_hist scripts are developed. These are preloaded with the location of the saved weights and model locations, and are designed per dataset. This can be ran by:
```shell
conda activate [environment]
python chart_hist_NMNIST.py
```
### Acknowledgements
All work is developed by Kaleb Keichel, while leverage AI chat bots to debug and replicate more complex architectures and encodings.