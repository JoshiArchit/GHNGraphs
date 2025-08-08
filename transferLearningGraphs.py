"""
Filename : comparisonGraphs.py
Author : Archit
Date Created : 7/14/2025
Description : 
Language : python3
"""
import regex as re

# modelFamilies = {"ALEXNET", "CONVNEXT", "DENSENET", "EFFICIENTNET", "GOOGLENET", "MNASNET",
#                  "MOBILENET", "REGNET", "RESNET", "RESNEXT", "SHUFFLENET",
#                  "SQUEEZENET1", "SWIN", "VGG", "WIDE_RESNET"}
modelFamilies = {"WIDE_RESNET", "GOOGLENET", "RESNET", "DENSENET", "MOBILENET", "RESNEXT",
                 "CONVNEXT"}
import matplotlib

matplotlib.use("TkAgg")  # or "QtAgg", "Agg", etc.

import matplotlib.pyplot as plt
import numpy as np


def family_from_model(model_name: str) -> str:
    """
    Guess the family by finding the longest matching prefix in MODEL_FAMILIES.
    Falls back to the raw model name if no match is found.
    """
    model_name = model_name.upper()
    matches = [fam for fam in modelFamilies if model_name.startswith(fam)]
    return max(matches, key=len) if matches else model_name


def drawVsGraph(json_list: dict[str, dict[str, dict[str, float]]]):
    """
    json_list = {
        "CIFAR10":  {model_name: {"top1": ..., "top5": ..., "time": ...}, ...},
        "CIFAR100": { ... }
    }
    """
    # -------------------- 1.  Collect data --------------------
    sources = list(json_list.keys())  # e.g. ["CIFAR10", "CIFAR100"]
    families = sorted(modelFamilies)  # consistent X-ordering
    data_matrix = np.full((len(sources), len(families)), np.nan)  # rows=source, cols=family

    for row, src in enumerate(sources):
        for model, metrics in json_list[src].items():
            fam = family_from_model(model)
            if fam in families and metrics["top1"] is not None:
                col = families.index(fam)
                data_matrix[row, col] = metrics["top1"]

    # -------------------- 2.  Plot --------------------
    fig, ax = plt.subplots(figsize=(14, 6))
    width = 0.8 / len(sources)  # bar width for grouped bars
    x = np.arange(len(families))

    for row, src in enumerate(sources):
        offsets = x - 0.4 + row * width + width / 2
        ax.bar(offsets, data_matrix[row], width, label=src)

    # Cosmetics
    ax.set_xticks(x)
    ax.set_xticklabels(families, rotation=45, ha="right")
    ax.set_ylabel("Top-1 Accuracy (%)")
    ax.set_title("Transfer-learning accuracy by model family")
    ax.legend(title="Trained model ➜ Test dataset")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.show()

# def drawVsGraphSubPlots(json_list: dict[str, dict[str, dict[str, float]]]):
#     """
#     Draws separate bar plots for each dataset (e.g., CIFAR10, CIFAR100) as subplots.
#     """
#     sources = list(json_list.keys())  # e.g. ["CIFAR10", "CIFAR100"]
#     families = sorted(modelFamilies)
#     n_sources = len(sources)
#
#     # Build data matrix
#     data_matrix = np.full((n_sources, len(families)), np.nan)
#     for row, src in enumerate(sources):
#         for model, metrics in json_list[src].items():
#             fam = family_from_model(model)
#             if fam in families and metrics["top1"] is not None:
#                 col = families.index(fam)
#                 data_matrix[row, col] = metrics["top1"]
#
#     # Subplots instead of grouped bars
#     fig, axes = plt.subplots(nrows=n_sources, figsize=(14, 4 * n_sources), sharex=True)
#
#     if n_sources == 1:
#         axes = [axes]  # make it iterable
#
#     x = np.arange(len(families))
#
#     for row, ax in enumerate(axes):
#         ax.bar(x, data_matrix[row], color='skyblue')
#         ax.set_title(f"{sources[row]} - Top-1 Accuracy by Model Family")
#         ax.set_ylabel("Top-1 Accuracy (%)")
#         ax.grid(axis="y", linestyle="--", alpha=0.4)
#         ax.set_xticks(x)
#         ax.set_xticklabels(families, rotation=45, ha="right")
#
#     plt.tight_layout()
#     plt.show()

def drawVsGraphSubPlots(json_list: dict[str, dict[str, dict[str, float]]]):
    """
    Draws separate bar plots (subplots) for each dataset (e.g., CIFAR10, CIFAR100).
    Uses a consistent y-axis scale across all subplots for visual comparability.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    sources = list(json_list.keys())
    families = sorted(modelFamilies)
    n_sources = len(sources)

    # Build data matrix (rows = datasets, cols = model families)
    data_matrix = np.full((n_sources, len(families)), np.nan)
    for row, src in enumerate(sources):
        for model, metrics in json_list[src].items():
            fam = family_from_model(model)
            if fam in families and metrics["top1"] is not None:
                col = families.index(fam)
                data_matrix[row, col] = metrics["top1"]

    # Determine consistent y-axis scale
    global_max = np.nanmax(data_matrix) + 10

    # Create subplots
    fig, axes = plt.subplots(nrows=n_sources, figsize=(14, 4 * n_sources), sharex=True)
    if n_sources == 1:
        axes = [axes]

    x = np.arange(len(families))

    colormap = {
        0: 'lightblue',
        1: 'lightgreen',
        2: 'lightcoral',
        3: 'lightsalmon',
    }

    for row, ax in enumerate(axes):
        color = colormap.get(row, 'gray')
        ax.bar(x, data_matrix[row], color=color, edgecolor='black', align='edge', width=0.5)
        ax.set_title(f"{sources[row]}", fontsize='xx-large')
        ax.set_ylabel("Top-1 Accuracy (%)", fontsize='x-large')
        ax.set_ylim(0, global_max)
        ax.tick_params(axis='y', labelsize='large')
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(families, rotation=45, ha="center", fontsize='x-large')

    plt.tight_layout()
#plt.savefig("transfer_learning_accuracy_comparison.png", dpi=300)
    plt.show()

def drawGroupedVsGraph(json_list: dict[str, dict[str, dict[str, float]]]):
    """
    Draw a single bar chart with grouped bars for each model family.
    Each group has 4 bars (one per dataset).
    """
    sources = list(json_list.keys())  # e.g. 4 datasets
    families = sorted(modelFamilies)
    n_sources = len(sources)

    # Build data matrix (rows = datasets, cols = model families)
    data_matrix = np.full((n_sources, len(families)), np.nan)
    for row, src in enumerate(sources):
        for model, metrics in json_list[src].items():
            fam = family_from_model(model)
            if fam in families and metrics["top5"] is not None:
                col = families.index(fam)
                data_matrix[row, col] = metrics["top5"]

    # Create grouped bars
    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(families))
    width = 0.8 / n_sources  # total width divided by number of sources

    colors = ['lightblue', 'lightgreen', 'lightcoral', 'lightsalmon']

    for row, src in enumerate(sources):
        offsets = x - 0.4 + row * width + width / 2
        ax.bar(offsets, data_matrix[row], width, label=src, color=colors[row % len(colors)], edgecolor='black')

    # Cosmetics
    ax.set_xticks(x)
    ax.set_xticklabels(families, rotation=0, ha="center", fontsize='15')
    ax.set_ylabel("Top-5 Accuracy (%)", fontsize='18')
    ax.set_title("Transfer-learning Top5 accuracy by model family for CIFAR-100 as test dataset", fontsize='18')
    ax.legend(
        fontsize='18',
        loc='upper center',
        bbox_to_anchor=(0.5, -0.08),
        ncol=1  # multiple columns so it's compact
    )
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()

    plt.savefig("transfer_learning_accuracy_comparison.png", dpi=300)
    plt.show()

def drawGroupedVsGraphHorizontal(json_list: dict[str, dict[str, dict[str, float]]]):
    """
    Draw a single horizontal bar chart with grouped bars for each model family.
    Each group has 4 bars (one per dataset).
    Legend is placed outside at the bottom center.
    """
    sources = list(json_list.keys())  # e.g. 4 datasets
    families = sorted(modelFamilies)
    n_sources = len(sources)

    # Build data matrix (rows = datasets, cols = model families)
    data_matrix = np.full((n_sources, len(families)), np.nan)
    for row, src in enumerate(sources):
        for model, metrics in json_list[src].items():
            fam = family_from_model(model)
            if fam in families and metrics["top5"] is not None:
                col = families.index(fam)
                data_matrix[row, col] = metrics["top5"]

    fig, ax = plt.subplots(figsize=(8, 8))
    y = np.arange(len(families))  # positions for each model family
    height = 0.8 / n_sources  # thickness of each bar

    colors = ['lightblue', 'lightgreen', 'lightcoral', 'lightsalmon']

    for row, src in reversed(list(enumerate(sources))):
        offsets = y - 0.4 + row * height + height / 2
        ax.barh(offsets, data_matrix[row], height,
                label=src, color=colors[row % len(colors)], edgecolor='black')

    # Cosmetics
    ax.set_yticks(y)
    ax.set_yticklabels(families, fontsize=13)
    ax.set_xlabel("Top-5 Accuracy (%)", fontsize=16)
    ax.set_title("Transfer-learning Top-5 Accuracy by Model Family\n(CIFAR-10 as Test Dataset)", fontsize=16)
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    # Legend outside bottom center
    ax.legend(
        fontsize=12,
        loc='upper center',
        bbox_to_anchor=(0.5, -0.12),
        ncol=1
    )

    plt.tight_layout(rect=[0, 0.05, 1, 1])
    plt.savefig("transfer_learning_accuracy_comparison_horizontal.png", dpi=300)
    plt.show()


def read_file_blocks(filename):
    with open(filename, 'r') as file:
        content = file.read()

    blocks = content.strip().split('\n\n')
    return blocks


def parseToJson(filename):
    json_data = {}
    # lines = read_file_blocks('eval_allmodels_ghn3tm8-c10-30p-c10_20361753_clean.txt')
    lines = read_file_blocks(filename)
    for i, line in enumerate(lines):
        # Extract information and build json
        parts = line.split('\n')
        if "results" in parts[0]:
            break
        model = parts[0].split(':')[1].split(' with')[0].strip().lower()



        # Extract top1, top5, and time
        metrics_match = re.search(r"top1=([\d.]+), top5=([\d.]+).*?time=([\d.]+)", parts[2])
        top1 = float(metrics_match.group(1)) if metrics_match else None
        top5 = float(metrics_match.group(2)) if metrics_match else None
        time = float(metrics_match.group(3)) if metrics_match else None

        # Add to json
        if model not in json_data:
            json_data[model] = {
                'top1': top1,
                'top5': top5,
                'time': time
            }
    return json_data


# filenames = [
#     ("CIFAR-10 RANDINIT with SGD Initialization for CIFAR-10 testing", "TransferLearning/C10onC10_randinit.txt"),
#     ("CIFAR-10 GHN3 Initialization for CIFAR-10 testing", "TransferLearning/C10onC10.txt"),
#     ("CIFAR-100 GHN3 Initialization transferred to CIFAR-10 for testing", "TransferLearning/C100onC10.txt"),
#     ("CIFAR-100 GHN3 Initialization + RANDINIT transferred to CIFAR-10 for testing", "TransferLearning/C100onC10_finetuned.txt"),
# ]

filenames = [
    ("CIFAR-100 RANDINIT with SGD Initialization for CIFAR-100 testing", "TransferLearning/C100onC100_randinit.txt"),
    ("CIFAR-100 GHN3 Initialization for CIFAR-100 testing", "TransferLearning/C100onC100.txt"),
    ("CIFAR-10 GHN3 Initialization transferred to CIFAR-100 for testing", "TransferLearning/C10onC100.txt"),
    ("CIFAR-10 GHN3 Initialization + RANDINIT transferred to CIFAR-100 for testing", "TransferLearning/C10onC100_finetuned.txt"),
]
jsonList = {}
for i, filename in enumerate(filenames):
    json_data = parseToJson(filename[1])
    jsonList[filename[0]] = json_data

# drawVsGraph(jsonList)
# drawVsGraphSubPlots(jsonList)
drawGroupedVsGraph(jsonList)
# drawGroupedVsGraphHorizontal(jsonList)
