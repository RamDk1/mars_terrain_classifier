# Mars Terrain Classifier

Classifying Mars surface features from NASA HiRISE orbital images using PyTorch and transfer learning with ResNet18.

<img src="confusion_matrix.png" alt="Confusion matrix" width="500">

## Overview

This project trains a deep learning model to recognize 8 types of Martian terrain in images from the HiRISE camera on NASA's Mars Reconnaissance Orbiter. Automatic classification like this can help scientists search large image archives for features of interest, such as craters, dunes, and seasonal polar features.

## Dataset

[Mars orbital image (HiRISE) labeled data set version 3.2](https://zenodo.org/records/4002935), created at NASA's Jet Propulsion Laboratory (JPL).

- 64,947 grayscale images (227×227) from 232 HiRISE source images
- 8 classes: other, crater, dark dune, slope streak, bright dune, impact ejecta, swiss cheese, spider
- Official train / validation / test split provided by the authors

**Data exploration findings:**
- The official label file contains **2,863 duplicate rows**. I verified that every duplicate had the same class and split, then removed them.
- The dataset is **highly imbalanced**: 82% of training images belong to the class *other*.

| Class | Train | Val | Test |
|---|---|---|---|
| other | 40,019 | 11,221 | 1,482 |
| crater | 3,598 | 1,337 | 89 |
| dark dune | 616 | 84 | 66 |
| slope streak | 924 | 602 | 49 |
| bright dune | 1,561 | 77 | 16 |
| impact ejecta | 343 | 126 | 7 |
| swiss cheese | 1,281 | 511 | 42 |
| spider | 637 | 217 | 42 |

## Method

- **Model:** ResNet18 pretrained on ImageNet, with the final layer replaced by a new layer for 8 classes (transfer learning)
- **Preprocessing:** grayscale converted to 3 channels, resized to 224×224, ImageNet normalization
- **Class imbalance:** weighted cross-entropy loss, with weights = total images / (8 × images in class)
- **Training:** Adam optimizer, learning rate 1e-4, batch size 32, 3 epochs, on a Kaggle T4 GPU (~3 min per epoch)
- **Model selection:** best epoch chosen by validation balanced accuracy

## Results

| Epoch | Train loss | Val accuracy | Val balanced accuracy |
|---|---|---|---|
| 1 | 0.314 | 0.828 | 0.696 |
| 2 | 0.141 | 0.820 | 0.755 |
| 3 | 0.100 | 0.863 | 0.772 |

**Test set (1,793 images never seen during training):**

| Metric | Score |
|---|---|
| Accuracy | 0.863 |
| Balanced accuracy | **0.784** |
| Macro F1 | 0.64 |

Because 83% of test images are *other*, a model that always predicts *other* would reach 83% accuracy but only 12.5% balanced accuracy. For this reason, I used **balanced accuracy** as the main metric.

| Class | Precision | Recall | F1 |
|---|---|---|---|
| other | 0.96 | 0.88 | 0.92 |
| crater | 0.62 | 0.84 | 0.71 |
| dark dune | 0.86 | 0.82 | 0.84 |
| slope streak | 0.38 | 0.88 | 0.53 |
| bright dune | 0.39 | 1.00 | 0.56 |
| impact ejecta | 0.13 | 0.57 | 0.21 |
| swiss cheese | 0.84 | 0.98 | 0.90 |
| spider | 0.72 | 0.31 | 0.43 |

## Analysis

- **Most errors involve the majority class *other*.** The model rarely confuses rare classes with each other, but it has difficulty separating them from common terrain.
- **Class weights improved recall on rare classes at the cost of precision.** For example, all 16 *bright dune* test images were found (recall 1.00), but 180 *other* images were predicted as rare classes, mostly *slope streak* (70) and *crater* (44).
- **The main weakness is *spider*:** 29 of 42 spiders were classified as *other*, while they were almost never confused with *swiss cheese*.
- Results for *impact ejecta* are not very reliable because the test set contains only 7 examples.

## Future work

- Train for more epochs, since validation balanced accuracy was still improving
- Try softer class weights to reduce false positives from *other*
- Add data augmentation and test larger models such as ResNet50

## Tools

Python, PyTorch, torchvision, pandas, scikit-learn, matplotlib, Kaggle Notebooks

## Citation

If you use the dataset, please cite: Mars orbital image (HiRISE) labeled data set version 3.2, Zenodo. DOI: [10.5281/zenodo.4002935](https://doi.org/10.5281/zenodo.4002935) 
