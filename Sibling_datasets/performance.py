import argparse
import json
import logging
import os
import pickle
import subprocess
from distutils.util import strtobool
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = ['Liberation Serif']  # Your preferred font
import numpy as np
import pandas as pd
import seaborn as sns
import tbparse
import torch
from PIL import Image
from tensorflow.python.summary.summary_iterator import summary_iterator
import sklearn.metrics as metrics
from tqdm import tqdm
from fiiireflyyy.files import get_all_files
from finetuning import Augment, SimCLR_eval, IndexableDataset, load_pretrained_backbone, load_empty_backbone

tags = {'Val CE loss_epoch': 'Validation Cross Entropy loss',
        'Train Acc': 'Train Accuracy', 'Cross Entropy loss_step': 'Cross Entropy loss', 'epoch': 'Epochs',
        'Cross Entropy loss_epoch': 'Cross Entropy loss',
        'Val Accuracy_step': 'Validation Accuracy', 'Val Accuracy_epoch': 'Validation Accuracy',
        'Val CE loss_step': 'Validation Cross Entropy loss'}

metric_mode = {'Val Accuracy': 'max',
               'Train Acc': 'max',
               'Cross Entropy loss': 'min',
               'Val CE loss': 'min', }

logger = logging.getLogger(__name__)
logging.getLogger("matplotlib").setLevel(logging.WARNING)
logging.getLogger("PIL").setLevel(logging.ERROR)

def denormalize(tensor, mean, std):
    mean = torch.tensor(mean).view(3, 1, 1)
    std  = torch.tensor(std).view(3, 1, 1)
    return (tensor * std + mean).clamp(0, 1)

def hex_to_RGB(hex_str):
    """ #FFFFFF -> [255,255,255]"""
    # Pass 16 to the integer function for change of base
    return [int(hex_str[i:i + 2], 16) for i in range(1, 6, 2)]


def name_to_hex(name):
    """blue -> #FFFFFF"""
    return matplotlib.colors.cnames[name]


def get_color_gradient(c1, c2, n):
    """
    Given two hex colors, returns a color gradient
    with n colors.
    """
    assert n > 1
    c1_rgb = np.array(hex_to_RGB(c1)) / 255
    c2_rgb = np.array(hex_to_RGB(c2)) / 255
    mix_pcts = [x / (n - 1) for x in range(n)]
    rgb_colors = [((1 - mix) * c1_rgb + (mix * c2_rgb)) for mix in mix_pcts]
    return ["#" + "".join([format(int(round(val * 255)), "02x") for val in item]) for item in rgb_colors]


def events_to_json():
    event_files = []
    # zstack_files = ff.get_all_files("/home/wlutz/PycharmProjects/SSL_hiv/MODELS/logs/finetuning")
    to_include = []
    to_exclude = []
    command = ["ls", "R", "/home/wlutz/PycharmProjects/SSL_hiv/MODELS/logs/finetuning"]
    result = subprocess.run(command, capture_output=True)
    temp_files = result.stdout.decode().split("\n")
    temp_files = [os.path.join("/MODELS/logs/finetuning", f) for f in temp_files]
    files = [x for x in temp_files if all(i in x for i in to_include) and (
        not any(e in x for e in to_exclude))]
    
    for file in files:
        if "tfevents" in file:
            event_files.append(file)
    
    for file in event_files:
        filepath = Path(file)
        params = filepath.parent
        json_event = {'Train Acc': [],
                      'epoch': [],
                      'Cross Entropy loss_epoch': [],
                      'Val Accuracy_step': [],
                      'Cross Entropy loss_step': [],
                      'Val CE loss_step': [],
                      'Val CE loss_epoch': [],
                      'Val Accuracy_epoch': []}
        for summary in summary_iterator(file):
            for value in summary.summary.value:
                json_event[value.tag].append(value.simple_value)
        
        with open(os.path.join(params, os.path.basename(params) + ".json"), "w") as f:
            json.dump(json_event, f)


def events_to_csv(args, fold="", path =""):
    path = str(os.path.join(args.model_root, args.pretext_id, args.finetuning_id+fold, args.event)) if not path else path
    if Path(path).is_dir():
        all_event = get_all_files(path, to_include=["events.out.tfevents", ], to_exclude=[".csv", ])
    else:
        all_event = [path, ]
    if len(all_event) == 0:
        raise Exception("No events found in {}".format(path))
    logger.info("Found {} events in {}".format(len(all_event), path))
    event = all_event[0]
    logger.info(f"Using event {event}")
    reader = tbparse.SummaryReader(str(os.path.join(path, event)))
    df = reader.scalars
    df.to_csv(path + ".csv", index=False)


def top_performances(metric='Val Accuracy_epoch', dtype='csv', where=""):
    # zstack_files = [x for x in ff.get_all_files(f"/home/wlutz/PycharmProjects/SSL_hiv/MODELS/logs/{where}") if
    #          "kfold" not in x]
    to_include = []
    to_exclude = ["kfold", ]
    command = ["ls", "R",
               f"/home/wlutz/PycharmProjects/SSL_hiv/MODELS/logs/{where}"]
    result = subprocess.run(command, capture_output=True)
    temp_files = result.stdout.decode().split("\n")
    temp_files = [os.path.join(
        f"/home/wlutz/PycharmProjects/SSL_hiv/MODELS/logs/{where}", f) for f
                  in temp_files]
    files = [x for x in temp_files if all(i in x for i in to_include) and (
        not any(e in x for e in to_exclude))]
    
    
    event_files = [file for file in files if "." + dtype in file]
    
    accuracies = []
    if dtype == "json":
        for file in event_files:
            json_event = json.load(open(file, 'r'))
            accuracies.append((file, max(json_event[metric])))
    if dtype == 'csv':
        for file in event_files:
            df = pd.read_csv(file, index_col=False)
            df = df[df['tag'] == metric]
            accuracies.append((file, df["value"].values[-1]))
    
    if metric_mode[metric] == 'max':
        accuracies = sorted(accuracies, key=lambda x: x[1], reverse=True)
    elif metric_mode[metric] == 'min':
        accuracies = sorted(accuracies, key=lambda x: x[1], reverse=False)
    
    return accuracies


def metric_comparison(self, monitor, files=None, title=""):
    if len(monitor) == 1:
        nrows, ncols = (1, 1)
    elif len(monitor) == 2:
        nrows, ncols = (1, 2)
    else:
        nrows, ncols = (2, 2)
    
    fig, axs = plt.subplots(nrows, ncols, squeeze=False, figsize=(10, 7))
    for m in range(len(monitor)):
        if m == 0:
            r, c = 0, 0
        elif m == 1:
            r, c = 0, 1
        elif m == 2:
            r, c = 1, 0
        else:
            r, c = 1, 1
        for xf in range(len(files)):
            df = pd.read_csv(files[xf], index_col=False)
            df = df[df["tag"] == monitor[m]]
            df.reset_index(inplace=True, drop=True)
            
            basename = os.path.basename(files[xf])
            types = ["ResNet", "VGG19", "VVG16"]
            type = "SSL"
            for t in types:
                if t in basename:
                    type = t
            label = type + "_" + basename.split("_")[-2] + basename.split("_")[-1][
                                                           :-4]  # + " b"+ basename.split("batch")[1][:-4]
            
            if len(files) > 1:
                gradient = get_color_gradient(name_to_hex('red'), name_to_hex('palegoldenrod'), len(files))
            else:
                gradient = ["tomato", ]
            if xf == 0:
                axs[r, c].plot([x for x in range(len(df['value']))], df['value'], color='red', alpha=1,
                               linewidth=1.5, label=label)
                
                last = df['value'].values[-1]
                last = round(last, 2)
                
                axs[r, c].axhline(y=last, xmin=0, xmax=1, linestyle='dashed', color='darkgrey',
                                  linewidth=1, )
                
                axs[r, c].text(x=5, y=last, s=f'{last}', color='k',
                               va='top' if metric_mode[monitor[m]] == 'max' else 'bottom',
                               ha='left', )
            else:
                axs[r, c].plot([x for x in range(len(df['value']))], df['value'], color=gradient[xf], alpha=0.7,
                               linewidth=1, label=label)
        axs[r, c].set_ylabel(monitor[m].replace("_epoch", ""), size=14)
        axs[r, c].set_xlabel("Epochs", size=14)
        axs[r, c].set_box_aspect(1)
    
    plt.legend(fancybox=True, framealpha=0.6, bbox_to_anchor=(1.1, 1.05))  # bbox_to_anchor=(1.1, 1.05))
    plt.suptitle(title, size=16)
    
    # plt.ylabel(tags[metric], fontdict={"fontsize": 15})
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.tight_layout()
    
    # self.metrics["comparison_plot"] = (fig, axs)
    plt.show()


class ModelPerformance():
    def __init__(self,
                 args,
                 fold=''):
        self.args = args
        
        self._backbone = load_pretrained_backbone(str(os.path.join(args.model_root, args.pretext_id,
                                                                   args.pretext_weights)), 2) \
            if args.pretrained == True else load_empty_backbone(args.pretext_embedding_size)
        self.fold=fold
        self.model = None
        self.augment = Augment(self.args)
        self.transform = self.augment.val_transform
        self.load_model(fold=fold)
        self.metrics = {}
        self.training = {"HIV": 1, "NI": 0, }
        self.testing = {"HIV": 1, "NI": 0, }
        
        
        
    def load_model(self, fold=''):
        
        self.model = SimCLR_eval(lr=self.args.lr, model=self._backbone, linear_eval=True)
        
        model_path = os.path.join(self.args.model_root, self.args.pretext_id, self.args.finetuning_id+self.fold,
                                  f"{self.args.pretext_id}_{self.args.finetuning_id}_Final.ckpt")
        logger.info("Loading model from {}".format(model_path))
        self.model.load_state_dict(torch.load(str(model_path))['state_dict'])
        
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False
    
    def test_unseen(self, tensor, show=False):
        tensor_unsqueezed = tensor.unsqueeze(0)
        with torch.no_grad():
            output = self.model(tensor_unsqueezed)
        
        prob = torch.nn.functional.softmax(output, dim=1)
        # prob[0, 1] is P(class = 1), prob[0, 0] is P(class = 0)
        positive_prob = prob[0, 1]
        prediction = torch.argmax(prob, dim=1)
        
        if show:
            img_norm = tensor.permute(1, 2, 0).numpy()  # normalized
            img_denorm = denormalize(tensor, self.augment.train_rgb_mean, self.augment.train_rgb_std)
            img_denorm = img_denorm.permute(1, 2, 0).numpy()
            fig, axes = plt.subplots(1, 2, figsize=(8, 4))
            axes[0].imshow(img_norm)
            axes[0].set_title("Normalized")
            axes[0].axis("off")
            axes[1].imshow(img_denorm)
            axes[1].set_title("Denormalized")
            axes[1].axis("off")
            plt.suptitle(f"Predicted class: {prediction[0]} - probability: {prob[0, prediction[0]]}")
            plt.tight_layout()
            plt.show()
        
        return prediction[0], prob[0, prediction[0]]
    
    def training_evolution(self, args, monitors,):
        csv_file =  str(os.path.join(args.model_root, args.pretext_id, args.finetuning_id+self.fold, args.event)) + ".csv"
        df = pd.read_csv(str(csv_file), index_col=False)
        self.metrics["training_evolution"] = {}
        for monitor in monitors:
            temp_df = df[df["tag"] == monitor]
            temp_df.reset_index(inplace=True, drop=True)
            self.metrics["training_evolution"][monitor] = temp_df["value"].values
    
    def plot_training_evolution(self, show=True):
        # csv_file = os.path.join(os.path.dirname(self.model_path),
        #                         os.path.basename(os.path.dirname(self.model_path)) + ".csv")
        csv_file =  str(os.path.join(args.model_root, args.pretext_id, args.finetuning_id+self.fold, args.event)) + ".csv"
        monitors = self.metrics["training_evolution"].keys()
        
        if len(monitors) == 1:
            nrows, ncols = (1, 1)
        elif len(monitors) == 2:
            nrows, ncols = (1, 2)
        else:
            nrows, ncols = (2, 2)
        
        fig, axs = plt.subplots(nrows, ncols, squeeze=False, figsize=(10, 7))
        for row in axs:
            # Use the first subplot in the row as the reference
            for ax in row[1:]:
                ax.sharey(row[0])
        for m, monitor in zip(range(len(monitors)), monitors):
            
            if m == 0:
                r, c = 0, 0
            elif m == 1:
                r, c = 0, 1
            elif m == 2:
                r, c = 1, 0
            else:
                r, c = 1, 1
            
            label = args.pretext_id + "_" + args.finetuning_id+self.fold
            
            values = self.metrics["training_evolution"][monitor]
            gradient = ["tomato", ]
            axs[r, c].plot([x for x in range(len(values))], values, color='red', alpha=1,
                           linewidth=1.5, label=label)
            
            last = values[-1]
            last = round(last, 2)
            
            axs[r, c].axhline(y=last, xmin=0, xmax=1, linestyle='dashed', color='darkgrey',
                              linewidth=1, )
            
            axs[r, c].text(x=5, y=last, s=f'{last}', color='k',
                           va='top' if metric_mode[monitor] == 'max' else 'bottom',
                           ha='left', )
            
            axs[r, c].set_ylabel(monitor.replace("_epoch", ""), size=14)
            axs[r, c].set_xlabel("Epochs", size=14)
            axs[r, c].set_box_aspect(1)
        
        plt.legend(fancybox=True, framealpha=0.6, bbox_to_anchor=(1.1, 1.05))  # bbox_to_anchor=(1.1, 1.05))
        plt.suptitle(f"Training evolution - {self.args.pretext_id}_{self.args.finetuning_id+self.fold}", size=16)

        # plt.ylabel(tags[metric], fontdict={"fontsize": 15})
        plt.xticks(fontsize=12)
        plt.yticks(fontsize=12)
        plt.tight_layout()
        
        # self.metrics["comparison_plot"] = (fig, axs)
        save_path = os.path.join(self.args.model_root, self.args.pretext_id, self.args.finetuning_id+self.fold, self.args.output)
        os.makedirs(save_path, exist_ok=True)
        # plt.savefig(f"{save_path}/Training evolution_{'_'.join(self.training.keys())}.png")
        if show:
            plt.show()
        plt.close()
    
    
    def confusion_matrix_from_bin(self,):
        predictions = []
        realities = []
        probabilities = []
        test_dataset = IndexableDataset(args, split="test",
                                              transform=self.transform,
                                              fold=0,)
        
        for xi in tqdm(range(len(test_dataset)), total=len(test_dataset), desc="CM: Testing on control targets"):
            tensor, y_true = test_dataset[xi]
            output = self.test_unseen(tensor=tensor,)
            predictions.append(output[0])
            probabilities.append(output[1])
            realities.append(y_true)
            
        
        probability_matrix = []
        mean_probability_matrix = []
        matrix = np.zeros((max(predictions)+1, max(realities)+1))

        for i in range(max(predictions)+1):
            probability_matrix.append([])
            mean_probability_matrix.append([])
            for j in range(max(realities)+1):
                probability_matrix[i].append([])
                mean_probability_matrix[i].append([])
                
        
        for i in tqdm(range(len(realities)), total=len(realities), desc="CM: construction of realities"):
            y_true = realities[i]
            y_pred = predictions[i]
            prob = probabilities[i]
            matrix[y_pred][y_true] += 1
            probability_matrix[y_pred][y_true].append(prob)
        
        pbar = tqdm(total = len(probability_matrix)*len(probability_matrix[0]), desc = "CM: computation of mean probabilities")
        for i in range(len(probability_matrix)):
            for j in range(len(probability_matrix[i])):
                if probability_matrix[i][j]:
                    mean_probability_matrix[i][j] = round(np.mean(probability_matrix[i][j]), 3)
                else:
                    mean_probability_matrix[i][j] = 0
                pbar.update(1)
        pbar.close()
        
        matrix_percent = np.empty(matrix.shape).tolist()
        matrix_labels = np.empty(matrix.shape).tolist()
        sums = np.sum(matrix, axis=0)
        
        pbar = tqdm(total = len(matrix)*len(matrix[0]), desc="CM: construction of confusion matrix")
        for i in range(len(matrix)):
            for j in range(len(matrix[i])):
                np.nan_to_num(matrix[i][j])
                percent = round(int(matrix[i][j]) / sums[j] * 100, 1) if int(matrix[i][j]) != 0 else "0"
                matrix_percent[i][j] = float(percent)
                matrix_labels[i][j] = f"{str(percent)}%\np={str(mean_probability_matrix[i][j])}"
                pbar.update(1)
        pbar.close()
        
        self.metrics["confusion"] = (matrix_percent, matrix_labels, mean_probability_matrix)
    
    def plot_confusion(self, show=True):
        matrix_percent, matrix_labels, _ = self.metrics["confusion"]
        fig, ax = plt.subplots(1, 1,)
                               # figsize=(7 / 4 * len(self.testing.keys()), 6 / 4 * len(self.training.keys())))
        
        fig.suptitle(f"{self.args.pretext_id} - {self.args.finetuning_id+self.fold}")
        sns.heatmap(ax=ax, data=matrix_percent, annot=matrix_labels, fmt='', cmap="Blues", vmin=0, vmax=100)
        ax.xaxis.tick_top()
        ax.xaxis.set_label_position('top')
        ax.set_ylabel("The input is classified as")
        ax.set_xlabel("The input is")
        
        ax.set_xticks([self.testing[x] + 0.5 for x in self.testing.keys()], self.testing.keys())
        ax.set_yticks([self.training[x] + 0.5 for x in self.training.keys()], self.training.keys())
        plt.tight_layout()
        save_path = os.path.join(self.args.model_root, self.args.pretext_id, self.args.finetuning_id+self.fold, self.args.output)
        os.makedirs(save_path, exist_ok=True)
        plt.savefig(f"{save_path}/confusion_{'_'.join(self.training.keys())}.png")
        if show:
            plt.show()
        plt.close()
    
    
    def extract_final_metrics_from_summary(self, filepath: str|Path|bytes, metric_filter=None) :
        """
        Opens a model summary txt file and extracts the final metrics section.

        Args:
            filepath: Path to the txt file

        Returns:
            A dictionary of metric names to float values
        """
        if os.path.exists(filepath):
            with open(filepath, "r") as f:
                lines = f.readlines()
        else:
            print(f"File {filepath} not found.")
            return
        metric_filter = [] if metric_filter is None else metric_filter
        
        final_metrics_section_index = 0
        for l, line in enumerate(lines):
            if "FINAL METRICS" in line:
                final_metrics_section_index = l
        
        metrics_lines = lines[final_metrics_section_index+2:]
        metrics = {}
        for metric_line in metrics_lines:
            key, value = metric_line.split(":", 1)
            if metric_filter:
                if key in metric_filter:
                    metrics[key] = float(value.strip())
            else:
                metrics[key] = float(value.strip())
            
        if not metrics:
            print("No final metrics found.")
        else:
            return metrics
            
    def get_kfold_metrics(self, metric_filter=None) :
        model_summary = os.path.join(self.args.model_root, self.args.pretext_id, self.args.finetuning_id, "summary.txt")
        model_metrics = self.extract_final_metrics_from_summary(model_summary, metric_filter=metric_filter)
        kfold_metrics = {}
        for metric_name, _ in model_metrics.items():
            kfold_metrics[metric_name] = []
            
        for fold in tqdm(range(self.args.kcv_folds), total=self.args.kcv_folds, desc="Getting KFold metrics"):
            fold_summary = os.path.join(self.args.model_root, self.args.pretext_id, self.args.finetuning_id, str(fold), "summary.txt")
            kfold_metric = self.extract_final_metrics_from_summary(fold_summary, metric_filter=metric_filter)
            if kfold_metric:
                for k_metric, k_value in kfold_metric.items():
                    kfold_metrics[k_metric].append(k_value)
                    
                
        self.metrics["model"] = model_metrics
        self.metrics["kcv"] = kfold_metrics
    
    def plot_kfold_metrics(self, show=True):
        model_metrics = self.metrics["model"]
        kfold_metrics = self.metrics["kcv"]
        n_metrics = len(model_metrics)
        
        plt.rcParams.update({
            "figure.dpi": 100,
            "font.family": "serif",
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 13,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
        })
        
        fig, axes = plt.subplots(1,n_metrics+1, figsize=(3 * (n_metrics + 1), 5))
        
        if n_metrics == 1:
            axes = [axes]
        
        model_color = "lightsteelblue"
        cv_color = "slateblue"
        
        rng = np.random.default_rng(42)
        
        for ax, metric_name in zip(axes[:-1], model_metrics.keys()):
            model_value = model_metrics[metric_name]
            kfold_values = np.asarray(kfold_metrics[metric_name])
            
            mean = np.mean(kfold_values)
            std = np.std(kfold_values)
            
            # Main bars
            ax.bar(0,model_value,width=0.6,color=model_color,edgecolor="black",linewidth=0.8,label="Model",zorder=2,)
            ax.bar(1, mean, width=0.6, color=cv_color, edgecolor="black", linewidth=0.8, label="K-Fold Mean", zorder=2,)
            
            # Error bar
            ax.errorbar( 1, mean, yerr=std, fmt="none", color="black", capsize=5, linewidth=1.2, zorder=4, )
            
            # Individual fold points
            jitter = rng.normal(0, 0.05, len(kfold_values))
            
            ax.scatter( np.ones(len(kfold_values)) + jitter, kfold_values, s=40, facecolor="white", edgecolor="black",
                linewidth=0.8, zorder=5, label="Individual folds" if metric_name == list(model_metrics.keys())[0] else None, )
            
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["Model", "K-Fold CV"])
            
            ax.set_title(metric_name, fontweight="bold")
            ax.set_ylabel("Score")
            
            # Publication-style grid
            ax.grid( axis="y", linestyle="--", linewidth=0.6, alpha=0.4, zorder=0, )
            
            # Remove unnecessary borders
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            
            ymax = max(model_value, np.max(kfold_values), mean + std)
            ymin = min(model_value, np.min(kfold_values))
            
            padding = (ymax - ymin) * 0.15 if ymax != ymin else 0.05
            
            ax.set_ylim( max(0, ymin - padding), ymax + padding,
            )
        
        summary_ax = axes[-1]
        
        metrics = list(model_metrics.keys())
        
        relative_diff = []
        
        for metric in metrics:
            model_value = model_metrics[metric]
            kfold_mean = np.mean(kfold_metrics[metric])
            
            diff = 100 * (model_value - kfold_mean) / kfold_mean
            relative_diff.append(abs(diff))
        
        bars = summary_ax.bar( metrics, relative_diff, color="lightgray", edgecolor="black")
        
        summary_ax.axhline( 0, color="black", linewidth=1,)
        
        summary_ax.set_ylabel("Absolute Relative Difference (%)")
        summary_ax.set_title("Model vs CV")
        
        summary_ax.grid( axis="y", linestyle="--", alpha=0.4, )
        
        summary_ax.spines["top"].set_visible(False)
        summary_ax.spines["right"].set_visible(False)
        
        summary_ax.tick_params(axis="x", rotation=30)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=3,
            frameon=False,
            bbox_to_anchor=(0.5, 0.95),
        )
        
        fig.suptitle(
            f"Model vs K-Fold Cross-Validation Performance ({self.args.finetuning_id})",
            fontsize=15,
            fontweight="bold",
            y=0.98,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        savepath = os.path.join(self.args.model_root, self.args.pretext_id, self.args.finetuning_id, self.args.output)
        plt.savefig(os.path.join(str(savepath), "model_vs_kcv.png"), dpi=150)
        if show:
            plt.show()
        plt.close()
        
    def test_screening_drugs(self):
        concatenated_predictions_per_reality = {}
        drug_bin_path = str(self.args.drug_bin_path)
        # confusion_hot_encoding = pickle.load(open(self.args.drug_hot_encoding, 'rb'))
        x_bin = np.load(drug_bin_path, )["arr_0"]
        # x_bin = np.transpose(x_bin, (0, 3, 1, 2))
        with open(drug_bin_path.replace('x.bin', 'y.bin'), "rb") as f:
            y_bin = np.fromfile(f, dtype=np.uint32)
        
        print(len(x_bin), len(y_bin))
        assert len(x_bin) == len(y_bin)
        # x_bin = x_bin[:100]
        print(f"Set of All y_true : {sorted(set(y_bin))}")
        for x in tqdm(range(len(x_bin)), total=len(x_bin), desc=f"Testing drugs for drug bin {os.path.basename(drug_bin_path)}"):
            y_true = y_bin[x]
            # if y_true != 0 and y_true != 1:
            
            # img = x_bin[x].transpose(1, 2, 0)
        
            tensor = self.transform(x_bin[x])
            # img_norm = tensor.permute(1, 2, 0).numpy()  # normalized
            # img_denorm = denormalize(tensor, self.augment.train_rgb_mean, self.augment.train_rgb_std)
            # img_denorm = img_denorm.permute(1, 2, 0).numpy()
            # fig, axes = plt.subplots(1, 2, figsize=(8, 4))
            # axes[0].imshow(img_norm)
            # axes[0].set_title("Normalized")
            # axes[0].axis("off")
            # axes[1].imshow(img_denorm)
            # axes[1].set_title("Denormalized")
            # axes[1].axis("off")
            # plt.tight_layout()
            # plt.show()
            
            output = self.test_unseen(tensor=tensor,)
            if not y_true in concatenated_predictions_per_reality.keys():
                concatenated_predictions_per_reality[y_true] = []
                
            # store (prediction, probability) per reality
            concatenated_predictions_per_reality[y_true].append((output[0].item(), output[1].item()))
        # add self.transform(image) ?
            
        return concatenated_predictions_per_reality
    
    def plot_test_screening_drugs(self,concatenated_prediction_per_reality, condition_index=0,
                                  classification_threshold=80, probability_threshold=0.8, show=True, ):
        confusion_hot_encoding = pickle.load(open(self.args.drug_hot_encoding, 'rb'))

        logger.info(f"concatenated drugs results : {concatenated_prediction_per_reality}")
        # if self.confusion_test_bins and self.confusion_hot_encoding:
        df = pd.DataFrame(columns=['Drug', f'class {condition_index} score', 'p', 'product'], index=None)
        
        plt.axhline(y=classification_threshold, color='gray', linestyle='dashed')
        plt.axvline(x=probability_threshold, color='gray', linestyle='dashed')

        # for r in range(len(confusion_matrix)):
        for reality, preds_probas in tqdm(concatenated_prediction_per_reality.items(), total=len(concatenated_prediction_per_reality.keys()), desc='Plotting drugs'):
            proba_class_condition = []
            for pred, proba in preds_probas:
                p = proba if pred == condition_index else 1 - proba
                proba_class_condition.append(p)
                
            positive_class_samples = 0
            for pred, proba in preds_probas:
                if pred == condition_index:
                    positive_class_samples += 1
            pred_class_condition = np.round(100 * positive_class_samples / len(preds_probas), 3)
            
            probability = np.round(float(np.mean(proba_class_condition)), 3)
            product = np.round(pred_class_condition * probability, 3)
            
            drug = [k for k, v in confusion_hot_encoding.items() if v == reality]
            if len(drug)>=1:
                drug = drug[0]
            df.loc[len(df)] = [drug, pred_class_condition, probability, product]
            # value = confusion_matrix[r][c]
            # print(drug, pred_class_condition, probability)
            
            color = 'gray'
            if pred_class_condition > classification_threshold and probability > probability_threshold:
                color = 'green'
            plt.scatter(x=probability, y=pred_class_condition, color=color)
                
        plt.ylabel("Classification score")
        plt.xlabel("Probability")
        plt.title(f"Classification score and probability for class {condition_index}")
        plt.ylim(0, 100)
        # eps = 1e-12
        # row = np.asarray(matrix_probabilities[0])
        # min_nonzero = row[row > eps].min()
        # plt.xlim( min_nonzero, 1)
        savepath = os.path.join(self.args.model_root, self.args.pretext_id, self.args.finetuning_id+self.fold,
                                self.args.output)
        
        plt.savefig(f"{savepath}/drug testing on class_{condition_index} second screen labeled.png")
        if show:
            plt.show()
        plt.close()
        
        # df = df.sort_values(by=[f'class {condition_index} score'], ascending=False)
        df = df.sort_values(by=[f'product'], ascending=False)
        print(df)
        df.to_csv(f"{savepath}/drug testing on class_{condition_index} second screen labeled.csv", index=False)
    
    def scores(self):
        test_dataset = IndexableDataset(self.args, split="test",
                                        transform=self.transform,
                                        fold=0)
        predictions = []
        realities = []
        for xi in tqdm(range(len(test_dataset)), total=len(test_dataset), desc="Testing model on unseen data "):
            tensor, y_true = test_dataset[xi]
            output = self.test_unseen(tensor=tensor)
            predictions.append(output[0].item())
            realities.append(int(y_true))
        
        positive_class = 1
        tp = tn = fp = fn = 0
        for y_true, y_pred in zip(realities, predictions):
            if y_true == y_pred:
                if y_pred == positive_class:
                    tp += 1
                else:
                    tn += 1
            else:
                if y_pred == positive_class:
                    fp += 1
                else:
                    fn += 1
        
        accuracy = round((tp + tn) / (tp + tn + fp + fn), 3)
        precision = round(tp / (tp + fp), 3) if (tp + fp) > 0 else 0.0
        recall = round(tp / (tp + fn), 3) if (tp + fn) > 0 else 0.0
        f1_score = round(2 * precision * recall / (precision + recall), 3) if (precision + recall) > 0 else 0.0
        
        self.metrics["accuracy"] = accuracy
        self.metrics["precision"] = precision
        self.metrics["recall"] = recall
        self.metrics["f1_score"] = f1_score
    
    def auc_roc_curve_binary(self):
        test_dataset = IndexableDataset(self.args, split="test",
                                        transform=self.transform,
                                        fold=0)
        predictions = []
        realities = []
        probabilities = []
        for xi in tqdm(range(len(test_dataset)), total=len(test_dataset), desc="AUC ROC computation"):
            tensor, y_true = test_dataset[xi]
            pred, prob = self.test_unseen(tensor=tensor)
            predictions.append(pred.item())
            probabilities.append(prob.item())
            realities.append(int(y_true))
        
        positive_class = 1
        positive_prob = [
            prob if pred == positive_class else 1 - prob
            for pred, prob in zip(predictions, probabilities)
        ]
        
        fpr, tpr, _ = metrics.roc_curve(realities, positive_prob, pos_label=positive_class)
        roc_auc = (
            metrics.roc_auc_score(realities, positive_prob, )
            if len(set(realities)) == 2
            else float("nan")
        )
        
        self.metrics["auc_roc"] = (round(roc_auc, 3), fpr, tpr)
    
    def plot_auc_roc(self, show=True):
        roc_auc, fpr, tpr = self.metrics["auc_roc"]
        plt.title("Receiver Operating Characteristic.")
        plt.plot(fpr, tpr, label="AUC = %0.2f" % roc_auc, color="olivedrab")
        plt.legend(loc="lower right")
        plt.plot([0, 1], [0, 1], "r--")
        plt.fill_between(fpr, tpr, alpha=0.3, color="olivedrab")
        plt.xlim([0, 1])
        plt.ylim([0, 1])
        plt.ylabel("True Positive Rate")
        plt.xlabel("False Positive Rate")
        save_path = os.path.join(
            self.args.model_root, self.args.pretext_id,
            self.args.finetuning_id+self.fold, self.args.output
        )
        os.makedirs(save_path, exist_ok=True)
        plt.savefig(os.path.join(str(save_path), f"aucroc_{'_'.join(self.training.keys())}.png"))
        if show:
            plt.show()
        plt.close()
    
    def summary(self,):
        def symbol_frame(symbol, text, width=40):
            text_length = len(text)
            whitespaces = (width - text_length - 2) / 2
            before_text = int(np.floor(whitespaces))
            after_text = int(np.ceil(whitespaces))
            return (
                f"{symbol * width}\n"
                f"{symbol}{' ' * before_text}{text}{' ' * after_text}{symbol}\n"
                f"{symbol * width}"
            )
        
        model_metrics = self.metrics.get("model")
        kfold_metrics = self.metrics.get("kcv")
        computed_metrics = list(model_metrics.keys()) if model_metrics else []
        
        model_label = f"{self.args.pretext_id}_{self.args.finetuning_id+self.fold.replace('/', '_')}"
        full_text = f"Performance summary for model {model_label}\n\n"
        
        accuracy = self.metrics.get("accuracy", float("nan"))
        full_text += (
            f"{symbol_frame('*', 'TRAINING METRICS')}\n"
        )
        for metric in computed_metrics:
            full_text += (
                f"{metric} : {round(model_metrics[metric], 3)}\n"
            )
        full_text += (
            f"{symbol_frame('*', 'TESTING METRICS')}\n"
            f"Test Accuracy    : {accuracy}\n"
            f"Precision        : {self.metrics.get('precision', float('nan'))}\n"
            f"Recall (TP rate) : {self.metrics.get('recall', float('nan'))}\n"
            f"F1 score         : {self.metrics.get('f1_score', float('nan'))}\n"
            f"AUC ROC          : {self.metrics['auc_roc'][0] if 'auc_roc' in self.metrics else float('nan')}\n"
            f"Brier score      : {self.metrics.get('brier_score', float('nan'))}\n"
            f"ECE              : {self.metrics.get('ece', float('nan'))}\n\n"
        )
        
        # K-Fold section — guarded with .get() since self.n_folds no longer exists
        if kfold_metrics:
            mean_kcv = {}
            std_kcv = {}
            relative_diff = {}
            
            for metric in computed_metrics:
                model_value = model_metrics[metric]
                kfold_mean = np.mean(kfold_metrics[metric])
                kfold_std = np.std(kfold_metrics[metric])
                
                diff = 100 * (model_value - kfold_mean) / kfold_mean
                mean_kcv[metric] = round(kfold_mean, 3)
                std_kcv[metric] = round(kfold_std, 3)
                relative_diff[metric] = round(diff, 3)
                
            full_text += (
                f"{symbol_frame('*', 'KFOLD CV')}\n"
                f"KFold CV scores across {self.args.kcv_folds} folds are:\n"
            )
            for metric in computed_metrics:
                full_text += (
                    f"{metric} : {mean_kcv[metric]} +/- {std_kcv[metric]}\n"
                    f"Relative difference: {relative_diff[metric]} %\n\n"
                )
            
        full_text += f"{symbol_frame('*', 'MODEL SUMMARY')}\n{self.model}\n\n"
        
        save_path = os.path.join(
            self.args.model_root, self.args.pretext_id,
            self.args.finetuning_id+self.fold, self.args.output
        )
        os.makedirs(save_path, exist_ok=True)
        out_file = os.path.join(str(save_path), f"{model_label}_summary.txt")
        with open(out_file, "w+") as f:
            f.write(full_text)
        
        print(full_text)
        print(f"Summary saved at: {out_file}")
    
    def kfold_performances(self, args):
        for fold in range(args.kcv_folds):
            fold="/"+str(fold)
            events_to_csv(args, fold=fold)
            model_perf = ModelPerformance(args, fold=fold)

            model_perf.training_evolution(args,
                                          monitors=["Train Acc", "Val Accuracy", "Cross Entropy loss", "Val CE loss"],
                                          )
            model_perf.plot_training_evolution(show=False)

            model_perf.confusion_matrix_from_bin()
            model_perf.plot_confusion(show=False)
            model_perf.get_kfold_metrics()  # metric_filter=["Val Accuracy", "Train Acc"])
            model_perf.plot_kfold_metrics(show=False)
            
            # concat_drugs = model_perf.test_screening_drugs()
            # model_perf.plot_test_screening_drugs(concat_drugs, show=False)
            model_perf.scores()
            model_perf.auc_roc_curve_binary()
            model_perf.plot_auc_roc(show=False)
            model_perf.calibration_metrics()
            model_perf.plot_reliability_diagram(show=False)
            model_perf.summary()
    
    def _get_bin_edges(self, positive_prob, n_bins, binning):
        """
        Compute bin edges for calibration binning.

        "equal_width": fixed edges spanning [0, 1] (classic ECE binning).
        "equal_frequency": quantile-based edges, giving ~equal sample count
            per bin. More robust when predictions cluster near 0 or 1, since
            equal-width bins near the extremes can end up nearly empty.
        """
        if binning == "equal_width":
            return np.linspace(0, 1, n_bins + 1)
        elif binning == "equal_frequency":
            quantiles = np.linspace(0, 1, n_bins + 1)
            edges = np.quantile(positive_prob, quantiles)
            edges = np.unique(edges)  # collapse duplicate edges (ties / degenerate probs)
            edges[0], edges[-1] = 0.0, 1.0  # anchor to full range for interpretability
            if len(edges) < 2:
                edges = np.array([0.0, 1.0])
            return edges
        else:
            raise ValueError(f"Unknown binning '{binning}'. Use 'equal_width' or 'equal_frequency'.")
    
    def _compute_ece(self, y_true, positive_prob, bin_edges):
        """
        Compute ECE and per-bin (lo, hi, count, confidence, accuracy) details
        given a fixed set of bin edges. Kept edge-agnostic so it can be reused
        both for the point estimate and inside the bootstrap loop.
        """
        n = len(y_true)
        n_bins = len(bin_edges) - 1
        ece = 0.0
        bin_details = []
        
        for i in range(n_bins):
            lo, hi = bin_edges[i], bin_edges[i + 1]
            if i == n_bins - 1:
                mask = (positive_prob >= lo) & (positive_prob <= hi)
            else:
                mask = (positive_prob >= lo) & (positive_prob < hi)
            
            bin_count = int(np.sum(mask))
            if bin_count > 0:
                bin_confidence = float(np.mean(positive_prob[mask]))
                bin_accuracy = float(np.mean(y_true[mask]))
                ece += (bin_count / n) * abs(bin_accuracy - bin_confidence)
                bin_details.append((lo, hi, bin_count, bin_confidence, bin_accuracy))
        
        return ece, bin_details
    
    def _bootstrap_ece_ci(self, y_true, positive_prob, bin_edges, n_bootstrap=1000, ci=0.95, seed=42):
        """
        Bootstrap confidence interval for ECE.

        Resamples (y_true, positive_prob) pairs with replacement and recomputes
        ECE each time. Bin edges are kept fixed (from the full test set) across
        resamples on purpose: re-deriving equal-frequency edges per bootstrap
        sample would fold bin-edge estimation noise into the interval, which
        isn't what we want to quantify here — we want sampling variability of
        the ECE estimate for a *given* binning, not variability of the binning
        itself.
        """
        rng = np.random.default_rng(seed)
        n = len(y_true)
        boot_eces = np.empty(n_bootstrap)
        
        for b in range(n_bootstrap):
            idx = rng.integers(0, n, size=n)
            boot_ece, _ = self._compute_ece(y_true[idx], positive_prob[idx], bin_edges)
            boot_eces[b] = boot_ece
        
        alpha = (1 - ci) / 2
        lo = float(np.quantile(boot_eces, alpha))
        hi = float(np.quantile(boot_eces, 1 - alpha))
        return lo, hi, boot_eces
    
    def calibration_metrics(self, n_bins=10, binning="equal_width", n_bootstrap=1000, ci=0.95):
        """
        Calcule le Brier score et l'Expected Calibration Error (ECE) pour la
        classe positive (binaire), avec comptage par bin, choix du binning
        (largeur égale / fréquence égale) et intervalle de confiance bootstrap
        pour l'ECE.

        Args:
            n_bins (int): Number of calibration bins.
            binning (str): "equal_width" or "equal_frequency".
            n_bootstrap (int): Number of bootstrap resamples for the ECE CI.
            ci (float): Confidence level for the ECE interval (e.g. 0.95).
        """
        test_dataset = IndexableDataset(self.args, split="test",
                                        transform=self.transform,
                                        fold=0)
        predictions = []
        realities = []
        probabilities = []
        for xi in tqdm(range(len(test_dataset)), total=len(test_dataset), desc="Calibration metrics computation :"):
            tensor, y_true = test_dataset[xi]
            pred, prob = self.test_unseen(tensor=tensor)
            predictions.append(pred.item())
            probabilities.append(prob.item())
            realities.append(int(y_true))
        
        positive_class = 1
        y_true = np.array(realities)
        positive_prob = np.array([
            prob if pred == positive_class else 1 - prob
            for pred, prob in zip(predictions, probabilities)
        ])
        
        # ---- Brier score ----
        brier = np.mean((positive_prob - y_true) ** 2)
        
        # ---- Expected Calibration Error ----
        bin_edges = self._get_bin_edges(positive_prob, n_bins, binning)
        ece, bin_details = self._compute_ece(y_true, positive_prob, bin_edges)
        
        # ---- Bootstrap CI for ECE ----
        ece_ci_lo, ece_ci_hi, boot_eces = self._bootstrap_ece_ci(
            y_true, positive_prob, bin_edges, n_bootstrap=n_bootstrap, ci=ci
        )
        
        self.metrics["brier_score"] = round(float(brier), 4)
        self.metrics["ece"] = round(float(ece), 4)
        self.metrics["ece_ci"] = (round(ece_ci_lo, 4), round(ece_ci_hi, 4))
        self.metrics["ece_ci_level"] = ci
        self.metrics["binning"] = binning
        self.metrics["calibration_bins"] = bin_details  # (lo, hi, count, confidence, accuracy)
    
    def plot_reliability_diagram(self, show=True):
        bin_details = self.metrics["calibration_bins"]
        bin_lowers = [b[0] for b in bin_details]
        bin_uppers = [b[1] for b in bin_details]
        bin_counts = [b[2] for b in bin_details]
        confidences = [b[3] for b in bin_details]
        accuracies = [b[4] for b in bin_details]
        
        bin_centers = [(lo + hi) / 2 for lo, hi in zip(bin_lowers, bin_uppers)]
        bin_widths = [(hi - lo) for lo, hi in
                      zip(bin_lowers, bin_uppers)]  # per-bin width now (equal_frequency bins vary)
        
        fig, ax = plt.subplots(figsize=(5.5, 5.5))
        # "Outputs" bars — actual accuracy per bin
        ax.bar(bin_centers, accuracies, width=bin_widths, edgecolor="black",
               color="#3B6FA0", label="Outputs", zorder=2)
        
        # "Gap" bars — stacked, showing |confidence - accuracy| per bin
        gap_bottoms = [min(a, c) for a, c in zip(accuracies, confidences)]
        gap_heights = [abs(c - a) for a, c in zip(accuracies, confidences)]
        ax.bar(bin_centers, gap_heights, bottom=gap_bottoms, width=bin_widths,
               edgecolor="red", color="red", alpha=0.3, hatch="//",
               label="Gap", zorder=3)
        
        # Sample count per bin, printed above each bar
        bar_tops = [b + g for b, g in zip(gap_bottoms, gap_heights)]
        for xc, top, n in zip(bin_centers, bar_tops, bin_counts):
            ax.text(xc, top + 0.02, f"n={n}", ha="center", va="bottom",
                    fontsize=7, rotation=90, color="dimgray")
        
        # Perfect calibration diagonal
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.5,
                label="Perfect calibration", zorder=1)
        
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.05, 1.15)
        ax.set_xlabel("Confidence")
        ax.set_ylabel("Observed positive class frequency")
        
        ece = self.metrics["ece"]
        ci_lo, ci_hi = self.metrics.get("ece_ci", (None, None))
        ci_level = self.metrics.get("ece_ci_level")
        title = f"Reliability Diagram - ECE = {ece:.4f}"
        if ci_lo is not None:
            title += f"  [{int(ci_level * 100)}% CI: {ci_lo:.4f}, {ci_hi:.4f}]"
        ax.set_title(title, fontsize=10)
        ax.legend(loc="upper left", fontsize=9)
        
        plt.tight_layout()
        
        save_path = os.path.join(
            self.args.model_root, self.args.pretext_id,
            self.args.finetuning_id + self.fold, self.args.output
        )
        os.makedirs(save_path, exist_ok=True)
        plt.savefig(os.path.join(str(save_path), "reliability_diagram.png"))
        if show:
            plt.show()
        plt.close()
    
    def plot_confidence_distribution(self, show=True):
        bin_details = self.metrics["calibration_bins"]
        
        # Extraire les confiances moyennes et les comptes pour chaque bin
        bin_confidences = [b[3] for b in bin_details]  # Confiance moyenne par bin
        bin_counts = [b[2] for b in bin_details]  # Nombre de prédictions par bin
        
        # Reconstruire les confiances individuelles
        all_confidences = []
        for confidence, count in zip(bin_confidences, bin_counts):
            all_confidences.extend([confidence] * count)  # Répéter la confiance moyenne pour chaque prédiction
        
        # Tracer l'histogramme
        plt.hist(all_confidences, bins=np.linspace(0, 1, 11), edgecolor='black')
        plt.xlabel("Confidence")
        plt.ylabel("Number of predictions")
        plt.title("Distribution of predicted confidences")
        
        save_path = os.path.join(
            self.args.model_root, self.args.pretext_id,
            self.args.finetuning_id + self.fold, self.args.output
        )
        os.makedirs(save_path, exist_ok=True)
        plt.savefig(os.path.join(str(save_path), "confidence_distribution.png"))
        if show:
            plt.show()
        plt.close()
        
def parse_args():
    """
    Parse command-line arguments for the downstream fine-tuning script.

    Argument groups:

    * **Paths** – project root, model root, checkpoint locations, log files.
    * **Hyper-parameters** – learning rate, batch size, image size, epochs, etc.
    * **Trainer** – monitor metric, early-stopping mode, TensorBoard save dir.
    * **DataLoaders** – RGB normalisation stats files, dataset directories.
    * **Miscellaneous** – k-fold cross-validation flags and paths.

    Returns:
        argparse.Namespace: Parsed arguments with defaults set for a standard
        Mock-HIV fine-tuning run.
    """
    
    # ------ PATHS
    parser = argparse.ArgumentParser(
        description="Train/validate a strong binary image classifier using the pretext task.")
    parser.add_argument("--root", type=Path, default=Path("/home/wlutz/PycharmProjects/SSL_hiv/"))
    parser.add_argument("--model_root", type=Path, default=Path("/mnt/ssd1/SSL_HIV/MODELS"))
    parser.add_argument("--pretext_weights", type=Path, default="imagenet100_checkpoints/PRETEXT_imagenet100_.ckpt-v3.ckpt/pytorch_model.bin")
    parser.add_argument("--event", type=Path, default=Path("F-logs/version_0"))
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--output", type=Path, default=Path("performance_output/"))
    parser.add_argument("--log_config", type=Path, default="/home/wlutz/PycharmProjects/SSL_hiv/scripts/logs/logging.config")
    # parser.add_argument("--rgb_mean", type=Path, default="unlabeled_train_rgb_mean.txt")
    parser.add_argument("--dataset_root", type=Path, default="/mnt/ssd1/SSL_HIV/DATASETS")
    parser.add_argument("--datafile_base_name", type=str, default="merged_screenings_(0_1)_")
    parser.add_argument("--pretext_embedding_size", type=int, default=128)

    
    parser.add_argument("--kcv_folds", type=int, default=5)
    
    parser.add_argument("--drug_hot_encoding", type=Path, default="/mnt/ssd1/SSL_HIV/DATASETS/Merged_labeled_second_screen/Drug_hot_encoding_merged_second_screen_labeled.bin")
    parser.add_argument("--drug_bin_path", type=Path, default="/mnt/ssd1/SSL_HIV/DATASETS/Merged_labeled_second_screen/merged_screenings_second_labeled_x.bin")
    # parser.add_argument("--drug_hot_encoding", type=Path, default="/mnt/ssd1/SSL_HIV/DATASETS/Merged_datasets_V5/Drug_hot_encoding.bin")
    # parser.add_argument("--drug_bin_path", type=Path, default="/mnt/ssd1/SSL_HIV/DATASETS/Merged_datasets_V5/merged_screenings_(all_drugs)_x.bin")

    parser.add_argument("--pretext_id", type=str, default="P-ImageNet100")
    parser.add_argument("--finetuning_id", type=str, default="F-MH-4339-5L-61-A")
    parser.add_argument("--rgb_mean", type=Path, default="/mnt/ssd1/SSL_HIV/DATASETS/Merged_datasets_V7/merged_screenings_(0_1)_train_rgb_mean.txt")
    # parser.add_argument("--rgb_std", type=Path, default="unlabeled_train_rgb_std.txt")
    parser.add_argument("--rgb_std", type=Path, default="/mnt/ssd1/SSL_HIV/DATASETS/Merged_datasets_V7/merged_screenings_(0_1)_train_rgb_std.txt")
    parser.add_argument("--dataset_dir", type=Path, default="Merged_datasets_V7/")
    parser.add_argument( "--pretrained",   type=lambda x: bool(strtobool(x)), default=True )

    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    logging.config.fileConfig(args.log_config, disable_existing_loggers=False)
    
    args.finetuning_id = "blabla"
    for letter in ["A", "B", "C", "D", "E", "F", "G" ]:
        args.finetuning_id = f"F-MH-4339-5L-61-{letter}"
        
        model_perf = ModelPerformance(args)
        events_to_csv(
            args, )  # path="/mnt/ssd1/SSL_HIV/MODELS/P-8M5L-06/idr_checkpoints/version_5324236/events.out.tfevents.1787150855.g1128.2282330.0")

        model_perf.training_evolution(args,
            monitors=["Train Acc", "Val Accuracy", "Cross Entropy loss", "Val CE loss"])
        model_perf.plot_training_evolution(show=False)

        model_perf.confusion_matrix_from_bin()
        model_perf.plot_confusion(show=False)
        model_perf.get_kfold_metrics()#metric_filter=["Val Accuracy", "Train Acc"])
        model_perf.plot_kfold_metrics(show=False)
    
        # concat_drugs = model_perf.test_screening_drugs()
        # model_perf.plot_test_screening_drugs(concat_drugs, show=False)
        model_perf.scores()
        model_perf.auc_roc_curve_binary()
        model_perf.plot_auc_roc(show=False)
        model_perf.calibration_metrics()
        model_perf.plot_reliability_diagram(show=False)
        model_perf.plot_confidence_distribution(show=False)
        model_perf.summary()

        # model_perf.kfold_performances(args)

