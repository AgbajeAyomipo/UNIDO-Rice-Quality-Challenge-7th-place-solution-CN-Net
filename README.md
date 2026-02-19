# UNIDO AfricaRice Quality Assessment Challenge – 7th Place Solution
### [https://zindi.africa/competitions/unido-africarice-quality-assessment-challenge](Competition Link)

**Author:** Agbaje Ayomipo  
**Team:** CN-Net (CrossEntropy and Nyatuka)  
**Environment:** Lightning Studio  
**Hardware:** NVIDIA A100 (40GB)

---

## Overview
This repository contains the **7th place** solution for the UNIDO AfricaRice Quality Assessment Challenge.  
The solution uses a **single multi-output regression model** to predict rice grain counts, morphology, and colour-related quality metrics directly from RGB images.
To run this notebook, simply upload this directory to your lightning studio, if you intend to run in a different environment, yo can do the same, but change paths to avoid errors, thank you.
Note that the dataset does not automatically appear, so you have to run the `fetch_files.ipynb` notebook first.
Lastly, since i tracked my metrics with wandb, my key was used, but for the sake of privacy, I have removed my key, you can fill yours in as seen `secret_value_0 = "fill_yours_in"` in the code, in case you do not have one and do not want to use this, simply comment the `logger = loggers[-1:],` line in the pl.Trainer class.
For the requirements, the notebooks handle it, al libraries needed are installed in it. For the `process_preds.ipynb`, you might run it in a different environment, so you coul also run the command `pip install -r requirements.txt`

---

## Model
- **Backbone:** `convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384`
- **Task:** Multi-target regression
- **Loss:** Huber Loss
- **Metric:** R² Score

---

## Data Pipeline
- Images loaded with PIL and resized to **768×768**
- Dataset mean/std used for normalisation
- Training augmentations include padding, flips, rotations, and normalisation
- Lazy loading via custom PyTorch Dataset + DataLoader for efficiency

---

## Notebooks
Two training notebooks are used:

1. **`nb1-unido-africarice-quality-assessment-challenge.ipynb`**  
   - Outputs raw logits for all targets

2. **`nb1-unido-africarice-quality-assessment-challenge_positive.ipynb`**  
   - Enforces positive-only outputs for non-negative targets  
   - Allows negative outputs only where valid

---

## Checkpointing & Ensembling
- Top **3 checkpoints** saved per notebook
- **Test-Time Augmentation (TTA)** used during inference
- Each notebook generates **3 submission CSVs**
- **6 CSV files** are combined and ensembled in the `process_preds` notebook to produce the final submission\
- Both notebooks are the same, just different folds and model output strategy

---

## Performance (Validation)
- **Mean R²:** ~0.89
- Strong performance across:
  - Total grain count
  - Broken, chalky, black, red, yellow counts
  - Whole kernel morphology
  - CIELAB colour features

---

## Inference
- ~**0.4s per image** on GPU (excluding preprocessing + TTA)
- CPU inference supported but slower

---

## Logging
- Experiments tracked with **Weights & Biases (wandb)**

---
