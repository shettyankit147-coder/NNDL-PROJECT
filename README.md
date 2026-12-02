# Chest X-Ray Pneumonia Classification

A deep learning project that classifies chest X-ray images into **NORMAL** and **PNEUMONIA** categories. The notebook compares a custom Convolutional Neural Network (CNN) with a pretrained DenseNet121 transfer-learning model.

## Project Overview

The project uses the Chest X-Ray Images (Pneumonia) dataset from Kaggle and TensorFlow/Keras to train and evaluate two image-classification models.

### Models

1. **Custom CNN** – a CNN built with convolution, batch-normalization, max-pooling, dense, and dropout layers.
2. **DenseNet121 Transfer Learning** – uses ImageNet-pretrained DenseNet121 as a frozen feature extractor with a custom binary-classification head.

Both models use data augmentation, balanced class weights, the Adam optimizer, binary cross-entropy loss, and early stopping.

## Dataset

- **Dataset:** [Chest X-Ray Images (Pneumonia) – Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
- **Classes:** `NORMAL`, `PNEUMONIA`
- **Image size:** 224 × 224 pixels
- **Dataset split reported by the notebook:**
  - Training: 5,216 images
  - Validation: 16 images
  - Testing: 624 images

The notebook downloads the dataset using the Kaggle CLI and expects this directory structure:

```text
chest_xray_data/
└── chest_xray/
    ├── train/
    │   ├── NORMAL/
    │   └── PNEUMONIA/
    ├── val/
    │   ├── NORMAL/
    │   └── PNEUMONIA/
    └── test/
        ├── NORMAL/
        └── PNEUMONIA/
```

## Technologies and Libraries

- Python
- TensorFlow / Keras
- NumPy
- Matplotlib
- Seaborn
- scikit-learn
- Kaggle API

## Setup and Execution

The notebook is designed to run in **Google Colab**.

1. Upload `OPENENDED.ipynb` to Google Colab.
2. In Colab, select **Runtime → Change runtime type → T4 GPU** (or another available GPU), if available.
3. Run the notebook cells in order.
4. When prompted, upload your Kaggle API token file (`kaggle.json`).
   - Generate it from your Kaggle account settings under **Create New Token**.
   - Keep this file private. Do not commit or share it.
5. The notebook installs the Kaggle CLI, downloads and extracts the dataset, trains both models, evaluates them, and displays a sample prediction.

### Main configuration

The notebook currently uses:

```python
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10
```

## Workflow

1. Install and configure the Kaggle CLI.
2. Download and extract the chest X-ray dataset.
3. Import libraries and check GPU availability.
4. Load training, validation, and test datasets.
5. Cache and prefetch the data pipeline.
6. Calculate class weights to help address class imbalance.
7. Apply random flip, rotation, and zoom augmentation.
8. Build and train the custom CNN.
9. Build and train the DenseNet121 transfer-learning model.
10. Evaluate both models using classification reports and confusion matrices.
11. Run inference on a sample test image and display the predicted class and confidence.

## Test Results

The notebook's recorded test-set classification reports show:

| Model | Test accuracy | NORMAL F1-score | PNEUMONIA F1-score |
|---|---:|---:|---:|
| Custom CNN | 90% | 0.86 | 0.92 |
| DenseNet121 Transfer Learning | 90% | 0.86 | 0.92 |

Each model was evaluated on 624 test images. These are the results recorded in the notebook; results may vary if the models are retrained.

## Important Notes and Limitations

- The validation split contains only **16 images**, which is very small for reliable model selection. A larger, representative validation set is recommended.
- The notebook uses the test set for final evaluation; it should not be used repeatedly to tune the model.
- The displayed confidence is the model's predicted probability-derived score, not a medically calibrated probability.
- This is an educational machine-learning project, **not a medical diagnostic tool**. It must not be used to diagnose, rule out, or make treatment decisions about pneumonia. Medical professionals must interpret X-rays.

## Repository Contents

```text
.
├── OPENENDED.ipynb
└── README.md
```

## Acknowledgements

- Dataset: [Paul Mooney – Chest X-Ray Images (Pneumonia), Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
- DenseNet121 pretrained weights: ImageNet, provided through TensorFlow/Keras.
