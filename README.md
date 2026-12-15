# Multilabel-Tomato-Leaf-Disease-Identification
Deep learning-based tomato leaf disease classification using EfficientNets and Vision Transformers, with k-fold cross-validation and ablation studies.

This repository contains notebook-based experiments on deep-learning approaches for identifying multiple tomato leaf diseases and conditions from leaf images. The uploaded research notebook includes Vision Transformer (ViT) training and ablation experiments, along with additional EfficientNetB7 experiments and evaluation visualizations.

## Project overview

The task is formulated as **multi-label image classification**: an image may be associated with more than one condition. The notebook uses a CSV annotation file containing image filenames and eight label columns.

The eight labels used in the notebook are:

1. Early blight
2. Healthy
3. Late blight
4. Leaf Miner
5. Magnesium Deficiency
6. Nitrogen Deficiency
7. Pottassium Deficiency
8. Spotted Wilt Virus

> Note: `Pottassium Deficiency` is the spelling used in the notebook's label column. Keep the spelling consistent with the annotation file unless the dataset itself is corrected.

## Main notebook

The primary notebook currently uploaded to this repository is:

**`Ablation study of Vision Transformer multilabel disease identification D22 (2).ipynb`**

It includes the following work:

- Image and multi-label annotation loading.
- A train/validation split using `train_test_split` with `test_size=0.2` and `random_state=42`.
- Vision Transformer experiments using the pretrained checkpoint `google/vit-base-patch16-224-in21k`.
- Multi-label prediction using sigmoid probabilities and a 0.5 threshold in the evaluation code.
- Training/validation loss and accuracy tracking.
- Macro ROC-AUC calculation where supported by the validation labels.
- Ablation experiments that vary augmentation, dropout, patch size, rescaling, and the number of transformer layers.
- Confusion-matrix and ROC-curve visualizations.
- Additional EfficientNetB7-based experiments and model evaluation code later in the notebook.

## Dataset

The notebook reads image files from a directory and their annotations from a CSV file. The original notebook uses Google Drive paths, so these paths must be changed to match the location of the data in your environment.

The CSV is expected to contain:

- A `filename` column.
- One binary annotation column for each of the eight labels listed above.

In the notebook's displayed data split, there are **3,945 samples**: 3,156 training samples and 789 validation samples.

The image files and annotation CSV are not included in this repository by default. Add the dataset only if you have permission to redistribute it. Otherwise, provide instructions for obtaining it separately.

## Vision Transformer ablation study

The notebook defines a baseline configuration and six ablation variants:

| Variant | Change from baseline |
|---|---|
| Baseline | Augmentation enabled; dropout 0.1; patch size 16; rescaling enabled; 12 layers |
| A1 – No Aug | Data augmentation disabled |
| A2 – No Dropout | Dropout set to 0.0 |
| A3 – Patch 8 | Patch size changed to 8 |
| A4 – Patch 32 | Patch size changed to 32 |
| A5 – No Rescale | Rescaling disabled |
| A6 – Fewer Layers | Transformer depth reduced to 4 layers |

The saved output table in the notebook reports the following validation results for this ablation run:

| Variant | Training accuracy | Validation accuracy | Validation loss |
|---|---:|---:|---:|
| Baseline | 0.9221 | 0.9076 | 0.2277 |
| A1 – No Aug | 0.9457 | 0.9038 | 0.2546 |
| A2 – No Dropout | 0.9318 | 0.9127 | 0.2179 |
| A3 – Patch 8 | 0.9299 | 0.9056 | 0.2209 |
| A4 – Patch 32 | 0.9259 | 0.9057 | 0.2274 |
| A5 – No Rescale | 0.9111 | 0.8896 | 0.2533 |
| A6 – Fewer Layers | 0.9302 | 0.9029 | 0.2345 |

These values are reproduced from the notebook's displayed ablation-results table. They should be interpreted in the context of that particular run and its data split.

## Other reported evaluation output

A separate ViT training run in the notebook reports:

- Highest training accuracy: 1.0000
- Highest validation accuracy: 0.9617
- Validation loss at the selected checkpoint: 0.1306
- Macro validation ROC-AUC: 0.9529

The notebook also contains a later training run with a displayed highest validation accuracy of 0.9639 and validation loss of 0.1203. These are outputs from separate runs and should not be combined with the ablation table as if they came from one experiment.

The notebook includes additional EfficientNetB7 evaluation code. Its outputs use different evaluation paths and metrics; they are therefore not presented here as directly comparable to the ViT results.

## Methodology and evaluation

The notebook includes code for:

- Training and validation loops.
- Early stopping and learning-rate scheduling in the ViT experiments.
- Precision, recall, and F1-score calculations.
- Macro ROC-AUC.
- Per-label and combined confusion-matrix visualizations.
- Per-label ROC curves.
- Training/validation loss and accuracy plots.

For multi-label classification, the notebook applies a 0.5 probability threshold in parts of its evaluation code. The notebook also contains different accuracy calculations in different sections. In particular, ordinary categorical accuracy, multi-label element-wise accuracy, and exact-match accuracy are not interchangeable. Consult the relevant code cell when interpreting any reported metric.

## Environment and dependencies

The notebook was developed in Google Colab and uses both PyTorch/Hugging Face and TensorFlow/Keras components. The imports and installation cells include packages from the following ecosystem:

- Python
- PyTorch
- torchvision
- Transformers
- TensorFlow / Keras
- scikit-learn
- NumPy
- pandas
- Matplotlib
- Pillow
- scikit-image
- LIME
- Captum
- KerasCV

The notebook also downloads the pretrained ViT checkpoint `google/vit-base-patch16-224-in21k` and uses ImageNet-pretrained EfficientNet weights in its EfficientNet section.

Because the notebook combines experiments from more than one framework and includes package-installation cells, a single tested, pinned `requirements.txt` is not yet provided. For reproducibility, use a clean environment and record the package versions used for a successful full run.

## Running the notebook

1. Open the notebook in Google Colab or a compatible Jupyter environment.
2. Make the dataset images and annotation CSV available.
3. Update `image_directory` and `csv_path` to point to your local or Drive locations.
4. Install the required packages listed in the notebook.
5. Run the notebook cells in order, selecting the experiment section you intend to reproduce.

The current notebook contains Google Colab-specific Drive mounting and file paths. These need to be adapted before running outside Colab.

## Repository contents

The repository currently includes the main research notebook and a `train/` directory. The dataset directory should only be made public if redistribution is permitted.

As the project is organized further, experiment outputs, figures, and environment specifications can be added in separate folders.

## Reproducibility notes

- Results depend on the dataset version, train/validation split, preprocessing, random seeds, package versions, and hardware.
- The notebook contains multiple experimental sections and repeated training/evaluation code. Read the corresponding section before comparing metrics.
- The displayed outputs are notebook run artifacts; rerunning the notebook may produce different results.
- Dataset files and trained model checkpoints may need to be obtained or generated separately.

## Citation

If you use this code, please cite the associated research work when a publication or preprint becomes available. Link to the article: https://www.mdpi.com/2079-9292/14/23/4762 

## Contact

For questions about this repository, please open a GitHub issue or contact the repository owner through their GitHub profile.
