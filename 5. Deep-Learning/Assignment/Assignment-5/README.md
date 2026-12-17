# Sign Language MNIST — Deep Learning Project

An end-to-end deep-learning study of static American Sign Language (ASL) letter recognition. The project compares fully connected neural networks with convolutional neural networks, explores unsupervised representations, and documents the importance of evaluating on a genuinely held-out test set.

## Project at a glance

- **Task:** classify 28 × 28 grayscale hand images into 24 static ASL letters (A–Y, excluding J).
- **Data preparation:** validate and clean the CSV files, remap labels to contiguous class indices, normalize pixels, and create a stratified training/validation split.
- **Unsupervised exploration:** PCA, a dense autoencoder, and K-Means clustering.
- **Supervised models:** MLP baseline and CNN experiments, including geometric data augmentation.
- **Reproducibility:** fixed random seed, reusable preprocessing/model modules, and focused unit tests.

> This is a static alphabet classifier, not a real-time camera application or a complete sign-language translation system. J and Z are not included because they require motion.

## Results

The figures below are the results recorded in the accompanying [project report](Assignment-5_Report.pdf). The notebook contains the experiments and visualizations.

| Model | Validation accuracy | Test accuracy | Validation–test gap |
|---|---:|---:|---:|
| MLP (dropout 0.3) | 96.41% | 73.49% | 22.92 pp |
| MLP experiment (dropout 0.5) | 70.13% | 52.20% | 17.93 pp |
| CNN, no augmentation | 100.00% | 92.74% | 7.26 pp |
| CNN with augmentation | 99.89% | **98.33%** | **1.56 pp** |

The augmented CNN uses small rotations, translations, and zooms. Horizontal flips are deliberately avoided because mirroring can change the meaning of a sign. The large MLP validation/test gap also illustrates why a separate test set matters: augmented near-duplicates in the training data can make a random validation split look overly optimistic.

Other reported findings:

- PCA needs 58 components for 90% and 113 components for 95% of the training-set variance.
- A 32-dimensional autoencoder latent representation achieved a reported validation MSE of 0.00454.
- K-Means with 24 clusters performed better on the autoencoder representation (ARI 0.1435, NMI 0.3729) than on raw pixels (ARI 0.0784, NMI 0.2513), but did not cleanly separate the letters.
- The test set contains 7,172 examples; its most frequent confusions in the augmented-CNN report include S→E, V→W, and Y→W.

## Repository contents

```text
.
├── Assignment-5_Report.pdf  # Detailed report, results, and theory answers
├── notebook.ipynb           # End-to-end analysis and model experiments
├── src/
│   ├── data_utils.py        # Validation, cleaning, label mapping, and preprocessing
│   └── models.py            # Autoencoder, MLP, and CNN builders
├── tests/
│   ├── test_data_utils.py
│   └── test_models.py
├── requirements.txt
└── pytest.ini
```

## Dataset

The Sign Language MNIST CSVs are not stored in this repository. Download the **Sign Language MNIST** dataset from [Kaggle](https://www.kaggle.com/datasets/datamunge/sign-language-mnist) and put the two files in a `data/` directory at the repository root:

```text
data/
├── sign_mnist_train.csv
└── sign_mnist_test.csv
```

Each row contains a label and 784 pixel values for one 28 × 28 image. The original labels cover 0–24 except 9 (J); Z is not represented. The notebook remaps the 24 available labels to indices 0–23. Dataset files are excluded by `.gitignore` to keep the repository lightweight.

## Setup

Python 3.11 is recommended. Create and activate a virtual environment, then install the project dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On macOS or Linux, activate the environment with:

```bash
source .venv/bin/activate
```

TensorFlow installation and hardware acceleration depend on your operating system and hardware. A compatible CPU setup is sufficient to follow the notebook, although training may take longer.

## Run the notebook

1. Download and place the CSVs as described above.
2. Open `notebook.ipynb` in Jupyter or VS Code with the Jupyter extension, using the environment created above.
3. Run the cells from top to bottom. Training cells fit the models; no pretrained model weights are included.

The notebook covers data validation and EDA, PCA, autoencoder reconstruction, K-Means comparisons, MLP/CNN training and evaluation, and written answers to the assignment's deep-learning theory questions.

## Run tests

From the repository root:

```bash
python -m pytest -q
```

The tests cover data schema validation and cleaning, missing-letter label remapping, normalization and image shapes, stratified splitting, model output shapes, and a small-batch training sanity check.

## Limitations

- Only static hand poses for 24 letters are classified; motion-based J and Z are absent.
- The dataset consists of cropped grayscale images, not continuous video or full signing.
- The random validation split can contain related/augmented examples; the held-out test score is a more meaningful generalization check.
- Reported metrics depend on the recorded experiment setup and may vary when models are retrained.
