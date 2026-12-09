# HIV_CNN

A small convolutional neural network (CNN), trained from scratch, that classifies fluorescence-microscopy images as **HIV-infected (1)** or **non-infected (NI, 0)**.

It is the baseline for the SimCLR self-supervised ResNet-50 in `finetuning.py`. The CNN trains on the same images, uses the same train/validation/test splits and augmentations, logs metrics under the same names, and writes its results in the same folder layout. That way `performance.py` can evaluate both models without changes, and their numbers can be compared directly.

## Repository layout

```
HIV_CNN/
├── data_viw.ipynb                 quick look at one .bin dataset (images + labels)
├── Sibling_datasets/
│   ├── data_cnn.py                loads the .bin files; augmentation and normalisation
│   ├── cnn_model.py               SimpleCNN + the Lightning training module (CNNClassifier)
│   ├── train_cnn.py               trains every dataset version and fold, then calibrates
│   ├── evaluate_cnn.py            test-set metrics and plots via performance.py, results tables
│   ├── compare_cnn.py             comparison graphs across dataset versions and folds
│   ├── screen_drugs_cnn.py        ranks the drugs of a screening bin with every trained run
│   ├── finetuning.py              SimCLR ResNet-50 fine-tuning (reference pipeline)
│   ├── performance.py             shared metrics and plotting (ModelPerformance)
│   ├── Datasets_tools.ipynb       utilities to inspect and fix .bin datasets
│   ├── CNN_README.txt             detailed notes on the code and the data format
│   └── Merged_datasets_V7 … V13/  datasets (not in git)
└── MODELS/CNN-scratch/            training runs: summaries and plots in git; checkpoints and logs are not
```

Datasets, checkpoints, TensorBoard logs, CSV files, presentations and PDFs are listed in `.gitignore`. Copy the datasets in separately.

## Data

Each `Merged_datasets_V<n>` folder (V7 to V13) splits the same **3331 images** in a different way. Every image is 224×224 RGB.

| File | Contents | How to read it |
|---|---|---|
| `*_x.bin` | uint8 images `(N, 224, 224, 3)`. This is an `.npz` archive despite the name | `np.load(p)["arr_0"]` |
| `*_y.bin` | raw uint32 labels, 1 = HIV, 0 = NI | `np.fromfile(p, dtype=np.uint32)` |
| `*_train_rgb_mean.txt` / `*_train_rgb_std.txt` | per-channel statistics of the training split, on a 0–255 scale | `"[r g b]"` |
| `Folds/5/*_fold_<k>_{train,val}_{x,y}.bin` | 5-fold cross-validation splits of train+val | same as above |

The test split is held out from both training and cross-validation. **V9's `Folds/` folder is incomplete**, so V9 is excluded by default.

## Model

`SimpleCNN` is made of four blocks. Each block has two 3×3 convolution + BatchNorm + ReLU layers followed by a 2×2 max-pool, and the blocks have 32, 64, 128 and 256 channels. After the blocks come global average pooling, dropout of 0.3 and a linear layer with 2 outputs. That makes about **1.2 M parameters** with no pretraining. For comparison, ResNet-50 has about 23 M.

Training:
- **Loss:** cross-entropy with balanced class weights and label smoothing of 0.05
- **Dropout:** 0.1
- **Optimiser:** AdamW (peak learning rate 3e-3, weight decay 1e-4)
- **Learning-rate schedule:** 5 epochs of linear warmup, then a cosine decay to 5% of the peak, updated every step
- **Weight averaging:** an exponential moving average (EMA, decay 0.995) of the weights is used for validation, checkpoint selection, calibration and evaluation
- **Augmentation:** RandomResizedCrop (70–100% of the image), horizontal and vertical flips, Gaussian blur, fluorescence intensity/gamma jitter and background shift
- **Checkpoint:** up to 150 epochs. The epoch with the lowest `Val CE loss` is kept, early stopping uses a patience of 25 epochs, and the seed is 42.
- **Calibration:** after training, temperature scaling is fitted on the validation set with LBFGS. It changes the confidence values (ECE, Brier score) but never the predicted class.

## Setup

Python 3.10+ with:

```
pip install torch torchvision pytorch-lightning numpy pandas matplotlib seaborn scikit-learn pillow tqdm tbparse tensorflow fiiireflyyy
```

`tensorflow`, `tbparse` and `fiiireflyyy` are only needed because `performance.py` uses them, but `evaluate_cnn.py` depends on `performance.py`, so install them too.

The default paths in `train_cnn.py` (`--model_root`, `--dataset_root`) point to `C:\abalaji_hiv\SSL_HIV\...`. Pass your own paths on the command line if your data is somewhere else.

## Usage

Run from `Sibling_datasets/`.

```bash
# Train: every dataset version except V9, all 5 folds each
python train_cnn.py --finetuning_id F-CNN-01

# Only some versions / one fold / a plain train-val run without folds
python train_cnn.py --datasets Merged_datasets_V7 Merged_datasets_V13
python train_cnn.py --kcv_single_fold 2
python train_cnn.py --datasets Merged_datasets_V10 --no_kcv

# Evaluate on the test split (takes the same dataset/fold options)
python evaluate_cnn.py --finetuning_id F-CNN-01

# Redraw the comparison graphs without evaluating again
python compare_cnn.py --results_dir <model_root>/CNN-scratch/F-CNN-01_results

# Drug screening: score every drug with every trained run, rank by the mean over runs
python screen_drugs_cnn.py --finetuning_id F-CNN-01 --drug_bin_path <screen>_x.bin --drug_hot_encoding <Drug_hot_encoding>.bin
```

For each drug and run, `screen_drugs_cnn.py` computes the same numbers as `performance.test_screening_drugs`: **score** is the % of the drug's images predicted NI, **p** is the mean calibrated probability of NI, and **product** is score × p (0–100). Drugs are ranked by the mean product over all sibling datasets and folds. `--condition_index 1` scores HIV instead of NI.

Training options: `--epochs` (150), `--batch_size` (32), `--lr` (3e-3), `--warmup_epochs` (5), `--weight_decay` (1e-4), `--label_smoothing` (0.05), `--dropout` (0.1), `--ema_decay` (0.995, 0 turns it off), `--monitor` (`Val CE loss`) with `--mode` (min), `--patience` (25), `--num_workers` (8), `--seed` (42). The values in brackets are the defaults.

### Outputs

```
MODELS/CNN-scratch/F-CNN-01_<V>[/<fold>]/
    F-checkpoints/                         best and last epoch (before calibration)
    F-logs/version_N/                      TensorBoard events
    summary.txt                            model, args, temperature, final metrics
    CNN-scratch_F-CNN-01_<V>_Final.ckpt    best epoch, with the calibrated temperature
    performance_output/                    confusion matrix, ROC, reliability diagram,
                                           confidence histogram, text summary

MODELS/CNN-scratch/F-CNN-01_results/       written by evaluate_cnn.py
    results_per_run.csv, results_by_dataset.csv, roc_curves.csv, training_curves.csv
    graphs/                                comparison plots from compare_cnn.py

MODELS/CNN-scratch/F-CNN-01_drug_screening/   written by screen_drugs_cnn.py
    drug_scores_per_run.csv                score, p, product per drug x dataset x fold
    drug_ranking.csv                       mean ± std over runs, mean product per dataset
    graphs/                                drug_ranking, score_vs_probability, sibling_agreement
```

## More detail

See [`Sibling_datasets/CNN_README.txt`](Sibling_datasets/CNN_README.txt) for a step-by-step walkthrough of each script. It also explains how `evaluate_cnn.py` reuses `performance.py` without modifying it.
