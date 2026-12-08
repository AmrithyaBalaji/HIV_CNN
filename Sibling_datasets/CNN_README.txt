CNN BASELINE: CODE AND DATASET FORMAT
=====================================

The CNN baseline has four files. Data flows through them like this:

    Sibling_datasets/Merged_datasets_V<n>/*.bin
            |
            v
    data_cnn.py     -> reads the .bin files, augments, normalises        (what the network sees)
    cnn_model.py    -> SimpleCNN + the Lightning training logic          (the network)
    train_cnn.py    -> trains, keeps the best epoch, calibrates, saves   (writes MODELS/...)
    evaluate_cnn.py -> reruns performance.py's metrics and plots on the test set


1. DATASET FORMAT
-----------------

Each version folder (Merged_datasets_V7 ... V13) splits the same 3331 images
differently. The files in one folder:

    Merged_datasets_V13/
      merged_screenings_(0_1)_train_x.bin       images
      merged_screenings_(0_1)_train_y.bin       labels
      merged_screenings_(0_1)_val_x.bin / _val_y.bin
      merged_screenings_(0_1)_test_x.bin / _test_y.bin
      merged_screenings_(0_1)_train_rgb_mean.txt    "[r g b]"  (0-255 scale)
      merged_screenings_(0_1)_train_rgb_std.txt     "[r g b]"
      Folds/5/merged_screenings_(0_1)_fold_<k>_{train,val}_{x,y}.bin   k = 0..4

  *_x.bin
      A NumPy .npz archive, even though it's named .bin. Holds uint8 images
      of shape (N, 224, 224, 3).
      Read with: np.load(p)["arr_0"]

  *_y.bin
      Raw uint32 values, one per image. 1 = HIV, 0 = NI.
      Read with: np.fromfile(p, dtype=np.uint32)

  *_rgb_mean.txt / *_rgb_std.txt
      Per-channel mean and std of the TRAINING split, on the 0-255 scale.
      Divided by 255 for Normalize.

  Folds/5/...
      5-fold cross-validation splits of train+val. The test set stays held out.
      Used only with --kcv.

(0_1) in the file names means the labels are 0 and 1.
V9's Folds/ folder is incomplete, so don't use --kcv on V9.


2. data_cnn.py: LOADING THE DATA
--------------------------------

This file reproduces the loading logic of finetuning.py (IndexableDataset and
Augment), so the CNN and the SimCLR ResNet see exactly the same data.

split_paths(args, split, fold) maps a split name to its two files:
  - train+finetune, val+finetune and test
        -> <dataset_root>/<dataset_dir>/<base><stage>_{x,y}.bin
  - train+kfold and val+kfold
        -> <kcv_bins>/5/<base>fold_<k>_<stage>_{x,y}.bin

BinDataset is a PyTorch Dataset:
  - It loads all images into memory as self.data (about 150 KB per image) and
    the labels as self.labels.
  - It checks that the number of images matches the number of labels.
  - It computes balanced class weights with n / (2 * count_c), so the rarer
    class counts more in the loss. Only the training set's weights are used.
  - __getitem__ returns (transform(PIL image), int label).

Transforms builds two pipelines. Both normalise with the training split's RGB
mean and std.

  train_transform (random, training only):
    - RandomResizedCrop 224, keeping 70-100% of the image (bicubic)
    - Horizontal and vertical flips
    - Gaussian blur (p = 0.2)
    - FluorescenceIntensityJitter: per-channel brightness x 0.8-1.2 and
      gamma 0.9-1.1 (p = 0.3). Simulates staining and exposure variation.
    - FluorescenceBackgroundShift: adds +/-0.02 to every pixel (p = 0.3).
      Simulates background autofluorescence.
    - ToTensor + Normalize

  val_transform (val and test):
    - ToTensor + Normalize

The output is a float32 tensor of shape (3, 224, 224), roughly zero-mean with
unit variance per channel.


3. cnn_model.py: THE NETWORK
----------------------------

SimpleCNN has four conv blocks. Each block is two 3x3 convolutions, each
followed by BatchNorm and ReLU, then a 2x2 max-pool:

    input             (B,   3, 224, 224)
    block 1 -> 32     (B,  32, 112, 112)
    block 2 -> 64     (B,  64,  56,  56)
    block 3 -> 128    (B, 128,  28,  28)
    block 4 -> 256    (B, 256,  14,  14)
    global avg pool   (B, 256)
    dropout 0.3 -> Linear(256, 2)  ->  logits (B, 2)

It has about 1.2M parameters. ResNet-50 has about 23M, and the CNN has no
pretraining.

CNNClassifier is a LightningModule wrapped around the network:
  - Loss: cross-entropy with the class weights and label_smoothing=0.2.
    With smoothing, the target is 0.9/0.1 instead of 1/0, which reduces
    overconfidence.
  - Metrics logged per epoch: "Cross Entropy loss", "Train Acc",
    "Val CE loss" and "Val Accuracy". These are the same names finetuning.py
    uses, so performance.py plots them without changes.
  - Optimiser: AdamW (lr 1e-3, weight decay 1e-4). The learning rate follows
    a cosine curve down to 5% of its start value over max_epochs.
  - Temperature scaling:
      - forward returns logits / T, with T = exp(log_temperature). T starts at 1.
      - The training optimiser never changes T.
      - After training, calibrate_temperature(val_loader) fits T with LBFGS so
        the validation NLL is as low as possible.
      - T > 1 softens overconfident probabilities. It never changes the
        predicted class, so accuracy stays the same and only calibration
        (ECE and Brier) improves.
      - T and the class weights are stored in the checkpoint.


4. train_cnn.py: TRAINING
-------------------------

Arguments in add_common_args. evaluate_cnn.py uses the same ones:
  - Paths: model_root, pretext_id (CNN-scratch), finetuning_id (F-CNN-01),
    dataset_root, dataset_dir, datafile_base_name, rgb_mean, rgb_std
  - Cross-validation: --kcv, kcv_folds, kcv_single_fold, kcv_bins

resolve_args does two things:
  - It sets kcv_bins to <dataset_dir>/Folds if you didn't give one.
  - It adds the dataset version to the run ID: F-CNN-01 becomes F-CNN-01_V8.
    All folder and file names are built from this ID, so runs on different
    versions never overwrite each other.

train_one(args, fold) runs once per fold:
  1. seed_everything(42) so runs are reproducible.
  2. make_loaders builds the train set (shuffled, augmented) and the val set
     (fixed order, no augmentation). The class weights come from the train set.
  3. Two callbacks watch Val Accuracy:
       - ModelCheckpoint keeps the best epoch, and save_last also keeps the
         last one.
       - EarlyStopping stops after 20 epochs without improvement.
  4. trainer.fit(...) trains. TensorBoard events go to F-logs/version_N.
  5. final_metrics records the last epoch's metrics plus "Best Val Accuracy".
  6. It reloads the best checkpoint. After fit, Lightning leaves the last
     epoch's weights in memory, so this step is what makes the saved model the
     best epoch.
  7. It calibrates the temperature on the val set.
  8. It writes summary.txt (model summary, args, temperature, then
     FINAL METRICS, which performance.py parses) and
     <pretext>_<id>_Final.ckpt.

Output layout:

    MODELS/CNN-scratch/F-CNN-01_V8[/k]/
        F-checkpoints/CNN-scratch_F-CNN-01_V8.ckpt   best epoch, not calibrated
        F-checkpoints/last.ckpt                      last epoch
        F-logs/version_N/                            TensorBoard events
        summary.txt
        CNN-scratch_F-CNN-01_V8_Final.ckpt           best epoch + calibrated T


5. evaluate_cnn.py: EVALUATION
------------------------------

It reuses performance.py without editing it, in three steps:
  - CNNPerformance(ModelPerformance) skips the parent __init__, which builds a
    ResNet-50. It sets the same attributes itself and overrides load_model to
    load CNNClassifier from _Final.ckpt. Every metric and plot method is
    inherited.
  - Two patches in main:
      - performance.args = args, because two methods read a global args.
      - performance.IndexableDataset = BinDataset, so the test set loads
        through data_cnn.py.
  - latest_event_dir picks the newest F-logs/version_N folder for the training
    curves. Older or aborted runs leave empty event folders behind.

evaluate_run runs on the TEST split, which training never touches. It does:
  - Training curves and the confusion matrix
  - Accuracy, precision, recall and F1
  - ROC/AUC
  - Calibration: ECE and Brier, the reliability diagram and the confidence
    histogram

If all 5 fold summaries exist, the plain run also gets the
model-vs-cross-validation comparison. Results go to
<run_dir>/performance_output/.


6. THINGS TO KEEP IN MIND
-------------------------

  - The test set is only used in evaluate_cnn.py. The val set is used twice:
    to pick the best epoch and to fit T. Val numbers are therefore slightly
    optimistic, which is why the test numbers are the ones to report.
  - summary.txt -> FINAL METRICS shows the last epoch (as in finetuning.py).
    The saved model is the best epoch; its score is the "Best Val Accuracy"
    line.
  - To compare V7-V13, run each version and then average the test metrics.
    A single version's result depends on that particular split.


7. HOW TO RUN
-------------

Single version (uses the --dataset_dir default):

    python train_cnn.py    --finetuning_id F-CNN-01
    python evaluate_cnn.py --finetuning_id F-CNN-01

A specific version, with 5-fold cross-validation:

    python train_cnn.py    --finetuning_id F-CNN-01 --dataset_dir Merged_datasets_V7 --kcv
    python evaluate_cnn.py --finetuning_id F-CNN-01 --dataset_dir Merged_datasets_V7 --kcv

All versions (PowerShell):

    foreach ($v in 7..13) {
        python train_cnn.py    --finetuning_id F-CNN-01 --dataset_dir "Merged_datasets_V$v" --num_workers 2
        python evaluate_cnn.py --finetuning_id F-CNN-01 --dataset_dir "Merged_datasets_V$v"
    }
