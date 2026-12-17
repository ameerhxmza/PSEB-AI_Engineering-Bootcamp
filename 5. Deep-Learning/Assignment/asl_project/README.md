# Sign Language MNIST: Deep Learning

An end-to-end computer vision project that explores and classifies static American Sign Language (ASL) hand signs from 28 × 28 grayscale images. The project combines reproducible data preparation, exploratory analysis, unsupervised learning, and supervised neural-network experiments.

The notebook is the guided project report, while reusable preprocessing and model-building code is kept in `src/` and covered by unit tests.

## What this project demonstrates

- Validating and cleaning tabular image data, including missing values, duplicates, and invalid labels.
- Mapping the original sign labels to 24 contiguous classes (A–Y, excluding J).
- Normalizing image pixels, reshaping images, and creating a stratified training/validation split.
- Exploring the dataset with class distributions, image visualizations, and pixel statistics.
- Comparing dimensionality reduction and unsupervised representations with PCA, a dense autoencoder, and K-Means.
- Building and evaluating a multilayer perceptron (MLP) and convolutional neural networks (CNNs), including data augmentation.
- Writing focused unit tests for preprocessing and model output behavior.

## Dataset

The repository includes the Sign Language MNIST CSV files in `data/`. Each example contains a label and 784 pixel values representing a 28 × 28 grayscale image. The dataset covers 24 static signs: J is omitted because it requires motion; Z is not represented in this dataset.

The dataset is also available from [Kaggle: Sign Language MNIST](https://www.kaggle.com/datasets/datamunge/sign-language-mnist). The notebook reads the included files directly:

- `data/sign_mnist_train.csv`
- `data/sign_mnist_test.csv`

## Results

The checked-in notebook reports the following test-set accuracy for its evaluated models:

| Model | Validation accuracy | Test accuracy |
| --- | ---: | ---: |
| MLP (256, 128) | 96.41% | 73.49% |
| CNN | 100.00% | 92.74% |
| CNN with augmentation | 99.89% | 98.33% |

These are the results captured in the notebook, not a guarantee of identical metrics on every machine. The notebook discusses the large validation/test gap for the non-augmented experiments: the training data contains augmented views of a relatively small set of original photos, so a random validation split can be overly optimistic. The separate test set is a more useful check of generalization.

## Repository layout

```text
asl_project/
├── data/
│   ├── sign_mnist_test.csv
│   └── sign_mnist_train.csv
├── src/
│   ├── data_utils.py       # Validation, cleaning, label mapping, and preprocessing
│   └── models.py           # Autoencoder, MLP, and CNN builders
├── tests/
│   ├── test_data_utils.py
│   └── test_models.py
├── notebook.ipynb          # EDA, experiments, visualizations, and discussion
├── pytest.ini
└── requirements.txt
```

## Getting started

Python 3.10 or newer is recommended. From the project directory, create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv
```

On Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install the requirements and run the test suite:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

To reproduce the analysis, open `notebook.ipynb` from this directory and run all cells from top to bottom. Training the neural networks can take several minutes and may benefit from a supported GPU.

## Implementation notes

- `src/data_utils.py` provides CSV loading, schema checks, cleaning, label remapping, pixel normalization, image reshaping, and stratified splitting.
- `src/models.py` provides compiled Keras builders for a dense autoencoder, an MLP, and a two-block CNN.
- The CNN augmentation uses small rotations, translations, and zooms; it intentionally avoids horizontal flipping because mirroring can change a sign's meaning.
- The notebook seeds NumPy and TensorFlow for repeatable experiments and uses early stopping when training the models.

## Limitations and next steps

This is an educational offline classification project, not a real-time sign-language translation application. It recognizes isolated static hand signs and does not model motion, language context, or continuous signing. Its benchmark results should not be interpreted as performance on diverse real-world camera conditions.

Potential next steps include evaluating on a signer-independent dataset split, testing robustness across lighting and backgrounds, and packaging inference behind a small user interface or API.

## Author

**Ameer Hxmza** — [GitHub](https://github.com/ameerhxmza)
