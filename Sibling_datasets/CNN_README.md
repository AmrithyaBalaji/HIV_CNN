CNN BASELINE: CODE AND DATASET FORMAT
=====================================

The CNN baseline has five files. Data flows through them like this:

    Sibling_datasets/Merged_datasets_V<n>/*.bin
            |
            v
    data_cnn.py     -> reads the .bin files, augments, normalises        (what the network sees)
    cnn_model.py    -> SimpleCNN + the Lightning training logic          (the network)
    train_cnn.py    -> trains every version and fold, keeps the best
                       epoch, calibrates, saves                          (writes MODELS/...)
    evaluate_cnn.py -> reruns performance.py's metrics and plots on the test set,
                       gathers every run into one results folder
    compare_cnn.py  -> comparison graphs across versions and folds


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
      Used by default; --no_kcv uses the plain train/val files instead.

(0_1) in the file names means the labels are 0 and 1.
V9's Folds/ folder is incomplete, so V9 is skipped by default (--exclude_datasets V9).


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
    dropout 0.1 -> Linear(256, 2)  ->  logits (B, 2)

It has about 1.2M parameters. ResNet-50 has about 23M, and the CNN has no
pretraining.

CNNClassifier is a LightningModule wrapped around the network:
  - Loss: cross-entropy with the class weights and label_smoothing=0.05.
    With smoothing, the target is 0.975/0.025 instead of 1/0. Earlier runs
    used 0.2, which held the model back (train accuracy stayed below val
    accuracy) and made it underconfident (fitted temperature about 0.63).
  - Metrics logged per epoch: "Cross Entropy loss", "Train Acc",
    "Val CE loss" and "Val Accuracy". These are the same names finetuning.py
    uses, so performance.py plots them without changes.
  - Optimiser: AdamW (peak lr 3e-3, weight decay 1e-4), on the raw weights only.
  - Learning rate, updated every step:
      - linear warmup from almost 0 to the peak over the first warmup_epochs (5)
      - then a cosine curve down to 5% of the peak at max_epochs
  - EMA of the weights:
      - The module holds two copies of SimpleCNN: net (trained by the
        optimiser) and ema_net (an exponential moving average of net).
      - After every training step, ema_net moves towards net with
        decay ema_decay (0.995, about 3 epochs of memory). The decay is lower
        in the first steps so the random initial weights fade quickly.
        BatchNorm running statistics are averaged the same way.
      - forward uses net in training mode and ema_net in eval mode. So
        validation, checkpoint selection, calibration and test evaluation all
        use the EMA weights, which are smoother than any single epoch's.
      - ema_decay=0 makes ema_net a plain copy of net, i.e. turns EMA off.
      - Checkpoints saved before EMA existed have no ema_net weights.
        load_state_dict then copies the net weights into ema_net, so old
        _Final.ckpt files still load in evaluate_cnn.py.
  - Temperature scaling:
      - forward returns logits / T, with T = exp(log_temperature). T starts at 1.
      - The training optimiser never changes T.
      - After training, calibrate_temperature(val_loader) fits T with LBFGS so
        the validation NLL is as low as possible.
      - T > 1 softens overconfident probabilities and T < 1 sharpens
        underconfident ones. It never changes the predicted class, so
        accuracy stays the same and only calibration (ECE and Brier) changes.
      - T and the class weights are stored in the checkpoint.


4. train_cnn.py: TRAINING
-------------------------

Arguments in add_common_args. evaluate_cnn.py uses the same ones:
  - Paths: model_root, pretext_id (CNN-scratch), finetuning_id (F-CNN-01),
    dataset_root, dataset_dir, datafile_base_name, rgb_mean, rgb_std
  - Datasets: --datasets (run only these folders), --exclude_datasets (V9).
    Without --datasets, every Merged_datasets_V* folder under dataset_root is
    run, in version order.
  - Cross-validation: on by default (--no_kcv turns it off), kcv_folds (5),
    kcv_single_fold (-1 = every fold), kcv_bins

Training arguments (defaults in brackets):
    --epochs (150)          --batch_size (32)       --lr (3e-3, peak)
    --warmup_epochs (5)     --weight_decay (1e-4)   --label_smoothing (0.05)
    --dropout (0.1)         --ema_decay (0.995)
    --monitor ("Val CE loss") with --mode (min)     --patience (25)
    --num_workers (8)       --seed (42)
    --resume (off): continue an interrupted run from F-checkpoints/last.ckpt
      and skip runs whose <pretext_id>_<finetuning_id>_Final.ckpt already
      exists. Rerun with the same arguments plus --resume.

resolve_args runs once per dataset and does two things:
  - It sets kcv_bins to <dataset_root>/<dataset_dir>/Folds if you didn't give one.
  - It adds the dataset version to the run ID: F-CNN-01 becomes F-CNN-01_V8.
    All folder and file names are built from this ID, so runs on different
    versions never overwrite each other.

train_one(args, fold) runs once per dataset and fold:
  1. seed_everything(42) so runs are reproducible.
  2. make_loaders builds the train set (shuffled, augmented) and the val set
     (fixed order, no augmentation). The class weights come from the train set.
  3. Two callbacks watch the monitored metric (Val CE loss, lower is better).
     It is computed with the EMA weights. The loss is used rather than
     accuracy because val accuracy jumps 3-5 points between epochs on a
     validation set of about 425 images.
       - ModelCheckpoint keeps the best epoch, and save_last also keeps the
         last one.
       - EarlyStopping stops after 25 epochs without improvement.
  4. trainer.fit(...) trains. TensorBoard events go to F-logs/version_N.
  5. final_metrics records the last epoch's metrics.
  6. It reloads the best checkpoint. After fit, Lightning leaves the last
     epoch's weights in memory, so this step is what makes the saved model the
     best epoch.
  7. validation_metrics recomputes "Best Val CE loss" and "Best Val Accuracy"
     for that epoch, before calibration, whichever metric was monitored.
     compare_cnn.py plots Best Val Accuracy against test accuracy.
  8. It calibrates the temperature on the val set.
  9. It writes summary.txt (model summary, args, temperature, then
     FINAL METRICS, which performance.py parses) and
     <pretext>_<id>_Final.ckpt.

Output layout:

    MODELS/CNN-scratch/F-CNN-01_V8[/k]/
        F-checkpoints/CNN-scratch_F-CNN-01_V8.ckpt   best epoch, not calibrated
        F-checkpoints/last.ckpt                      last epoch
        F-logs/version_N/                            TensorBoard events
        summary.txt
        CNN-scratch_F-CNN-01_V8_Final.ckpt           best epoch + calibrated T

Each checkpoint holds both net and ema_net, about 9 MB.


5. evaluate_cnn.py: EVALUATION
------------------------------

It reuses performance.py without editing it, in three steps:
  - CNNPerformance(ModelPerformance) skips the parent __init__, which builds a
    ResNet-50. It sets the same attributes itself and overrides load_model to
    load CNNClassifier from _Final.ckpt. Every metric and plot method is
    inherited.
  - Two patches in main:
      - performance.args = args (per dataset), because two methods read a
        global args.
      - performance.IndexableDataset = BinDataset, so the test set loads
        through data_cnn.py.
  - latest_event_dir picks the newest F-logs/version_N folder for the training
    curves. Older or aborted runs leave empty event folders behind.

It loops over the same datasets and folds as train_cnn.py and skips any run
that has no _Final.ckpt yet. evaluate_run runs on the TEST split, which
training never touches. It does:
  - Training curves and the confusion matrix
  - Accuracy, precision, recall and F1
  - ROC/AUC
  - Calibration: ECE and Brier, the reliability diagram and the confidence
    histogram

If all 5 fold summaries exist, a plain (--no_kcv) run also gets the
model-vs-cross-validation comparison. Each run's results go to
<run_dir>/performance_output/.

Everything is then gathered in one results folder (--results_dir, default
<model_root>/<pretext_id>/<finetuning_id>_results):

    results_per_run.csv       one row per dataset x fold: test metrics + best val metrics
    results_by_dataset.csv    mean and std over folds, one row per dataset
    roc_curves.csv            ROC points of every run
    training_curves.csv       per-epoch training/validation metrics of every run
    graphs/                   comparison graphs from compare_cnn.py
    runs/<V>/fold_<k>/        copy of each run's performance_output/ and summary.txt


6. compare_cnn.py: COMPARISON GRAPHS
------------------------------------

Called at the end of evaluate_cnn.py, or on its own to redraw the graphs
from an existing results folder:

    test_metrics_by_dataset.png   accuracy, precision, recall, F1, AUC: mean +- std over folds
    calibration_by_dataset.png    ECE and Brier score
    roc_by_dataset.png            mean ROC curve of each dataset
    training_curves.png           validation accuracy and loss per epoch, mean over folds
    fold_heatmaps.png             test accuracy and AUC for every dataset x fold
    val_vs_test_accuracy.png      best validation accuracy against test accuracy


7. THINGS TO KEEP IN MIND
-------------------------

  - The test set is only used in evaluate_cnn.py. The val set is used twice:
    to pick the best epoch and to fit T. Val numbers are therefore slightly
    optimistic, which is why the test numbers are the ones to report.
  - summary.txt -> FINAL METRICS shows the last epoch (as in finetuning.py).
    The saved model is the best epoch; its scores are the "Best Val CE loss"
    and "Best Val Accuracy" lines.
  - Compare settings with results_by_dataset.csv (mean over folds), not a
    single split. A single split's result depends on how it happened to fall.
  - Use a new --finetuning_id when you change settings (e.g. F-CNN-02), so new
    runs don't overwrite old ones and both can be compared.
  - 150 epochs x 6 versions x 5 folds is a long job. Try a setting on one
    version first (--datasets Merged_datasets_V10).
  - If the first epochs are unstable, lower the peak learning rate (--lr 1e-3).


8. HOW TO RUN
-------------

Run from Sibling_datasets/.

Every version except V9, all 5 folds each:

    python train_cnn.py    --finetuning_id F-CNN-02
    python evaluate_cnn.py --finetuning_id F-CNN-02

Only some versions, one fold, or a plain train/val run:

    python train_cnn.py --finetuning_id F-CNN-02 --datasets Merged_datasets_V7 Merged_datasets_V13
    python train_cnn.py --finetuning_id F-CNN-02 --kcv_single_fold 2
    python train_cnn.py --finetuning_id F-CNN-02 --datasets Merged_datasets_V10 --no_kcv

evaluate_cnn.py takes the same --datasets / --kcv_single_fold / --no_kcv options.

Redraw the comparison graphs without evaluating again:

    python compare_cnn.py --results_dir <model_root>/CNN-scratch/F-CNN-02_results
