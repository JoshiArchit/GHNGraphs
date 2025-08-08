"""
Filename : modelGraphs.py
Author : Archit
Date Created : 6/12/2025
Description : Helper code to make graph generation easier.
NOTE - There is a lot of repeated code which can be made more generic but I dont see a need to do
that as it's not a priority.
Language : python3
"""

import re
from collections import defaultdict
import matplotlib
import pandas as pd

matplotlib.use("TkAgg")  # Add this BEFORE importing pyplot
import matplotlib.pyplot as plt

# import matplotlib.colormaps as cm

modelFamilies = {"ALEXNET", "CONVNEXT", "DENSENET", "EFFICIENTNET", "GOOGLENET", "MNASNET",
                 "MOBILENET", "REGNET", "RESNET", "RESNEXT", "SHUFFLENET",
                 "SQUEEZENET1", "SWIN", "VGG", "WIDE_RESNET"}

# modelFamilies = {"WIDE_RESNET", "GOOGLENET", "RESNET", "DENSENET", "MOBILENET", "RESNEXT",
#                  "CONVNEXT"}


def read_file_blocks(filename):
    with open(filename, 'r') as file:
        content = file.read()

    blocks = content.strip().split('\n\n')
    return blocks


def get_model_family(model):
    model = model.upper()
    for family in modelFamilies:
        if model.startswith(family):
            return family
    return "UNKNOWN"


def plot_family_performance_c10(jsonList, metric='averageTop1',
                                title='Model Family Performance vs Training Split'):
    x_splits = sorted([int(k) for k in jsonList.keys()])  # ['10', ..., '100'] → [10, ..., 100]
    family_metrics = {}

    # Assign a unique color to each family

    # Collect data: {family: [metric_at_10, metric_at_20, ..., metric_at_100]}
    for split in map(str, x_splits):
        split_data = jsonList[split]
        for family, stats in split_data.items():
            if family not in family_metrics:
                family_metrics[family] = []
            family_metrics[family].append(stats.get(metric, 0))  # default to 0 if missing

    num_families = len(family_metrics)
    color_map = plt.get_cmap('tab20',
                             num_families)
    family_list = sorted(family_metrics.keys())
    # colors = {family: color_map(i) for i, family in enumerate(family_list)}

    # Plotting
    plt.figure(figsize=(12, 8))
    # for family, values in family_metrics.items():
    #     plt.plot(x_splits, values, marker='o', label=family)
    for i in family_list:
        # plt.plot(x_splits, family_metrics[i], marker='o', label=i, color=colors[i])
        plt.plot(x_splits, family_metrics[i], marker='o', label=i)

    plt.title(title, fontsize='20')
    plt.xticks(x_splits, [f"{x}%" for x in x_splits], fontsize='20')
    plt.xlabel("Training data volume split (%)", fontsize='20')
    plt.yticks(fontsize='20')
    plt.ylabel(metric, fontsize='20')
    plt.grid(True)
    #plt.legend(bbox_to_anchor=(1.05, 1), loc='lower center', ncol=1)
    # Legend in one row at the bottom
    plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize='20')
    plt.tight_layout()
    plt.savefig(
        f"C10Graphs/10_100pSplits/Model_Families/all_model_family_performance_{metric}.png",
        dpi=300)
    #plt.show()


def plot_individual_family_performance_c10(jsonList, family_name, metric):
    x_splits = sorted([int(k) for k in jsonList.keys()])  # [10, 20, ..., 100]
    model_scores = {}

    for split in map(str, x_splits):
        family_data = jsonList.get(split, {}).get(family_name.upper())
        if family_data:
            for model in family_data.get('models', []):
                name = model['name']
                value = model.get(metric)
                if name not in model_scores:
                    model_scores[name] = []
                model_scores[name].append(value)
        else:
            # If the family wasn't present at this split, pad None or previous value
            for model in model_scores:
                model_scores[model].append(None)
    # Plotting
    plt.figure(figsize=(8, 4))
    for model_name, values in model_scores.items():
        plt.plot(x_splits, values, marker='o', label=model_name)

    plt.title(
        f"{family_name} family of models - {metric} over Training data volume splits for CIFAR10")
    plt.xticks(x_splits, [f"{x}%" for x in x_splits])
    plt.xlabel("Training Data Split (%)")
    plt.ylabel(f"{metric} accuracy%")
    plt.grid(True)
    # plt.legend(bbox_to_anchor=(1.05, 1), loc='lower center')
    # plt.legend(ncol=3)
    plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3)
    plt.tight_layout()

    plt.savefig(f"C10Graphs/10_100pSplits/Model_Families/{family_name}_{metric}_performance.png",
                dpi=300)
    # plt.show()

def plot_individual_family_performance_c10_classSplit(jsonList, family_name, metric):
    x_splits = sorted([int(k) for k in jsonList.keys()])  # [10, 20, ..., 100]
    model_scores = {}

    for split in map(str, x_splits):
        family_data = jsonList.get(split, {}).get(family_name.upper())
        if family_data:
            for model in family_data.get('models', []):
                name = model['name']
                value = model.get(metric)
                if name not in model_scores:
                    model_scores[name] = []
                model_scores[name].append(value)
        else:
            # If the family wasn't present at this split, pad None or previous value
            for model in model_scores:
                model_scores[model].append(None)
    # Plotting
    plt.figure(figsize=(8, 4))
    for model_name, values in model_scores.items():
        plt.plot(x_splits, values, marker='o', label=model_name)

    plt.title(
        f"{family_name} family of models - {metric} over available classes during GHN-3 training for CIFAR10")
    plt.xticks(x_splits, [f"{x}" for x in x_splits])
    plt.xlabel("Available classes during GHN-3 training")
    plt.ylabel(f"{metric} accuracy%")
    plt.grid(True)
    # plt.legend(bbox_to_anchor=(1.05, 1), loc='lower center')
    # plt.legend(ncol=3)
    plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3)
    plt.tight_layout()

    plt.savefig(f"C10Graphs/ClassSplits/Model_Families/{family_name}_{metric}_performance.png",
                dpi=300)
    # plt.show()

def plot_family_performance_c100(jsonList, metric='averageTop1',
                                 title='Model Family Performance vs Training Split'):
    x_splits = sorted([int(k) for k in jsonList.keys()])  # ['10', ..., '100'] → [10, ..., 100]
    family_metrics = {}

    # Assign a unique color to each family

    # Collect data: {family: [metric_at_10, metric_at_20, ..., metric_at_100]}
    for split in map(str, x_splits):
        split_data = jsonList[split]
        for family, stats in split_data.items():
            if family not in family_metrics:
                family_metrics[family] = []
            family_metrics[family].append(stats.get(metric, 0))  # default to 0 if missing

    num_families = len(family_metrics)
    color_map = plt.get_cmap('tab20',
                             num_families)
    family_list = sorted(family_metrics.keys())
    # colors = {family: color_map(i) for i, family in enumerate(family_list)}

    # Plotting
    plt.figure(figsize=(12, 8))
    # for family, values in family_metrics.items():
    #     plt.plot(x_splits, values, marker='o', label=family)
    for i in family_list:
        # plt.plot(x_splits, family_metrics[i], marker='o', label=i, color=colors[i])
        plt.plot(x_splits, family_metrics[i], marker='o', label=i)

    plt.title(title, fontsize='20')
    plt.xticks(x_splits, [f"{x}%" for x in x_splits], fontsize='20')
    plt.xlabel("Training data volume split (%)", fontsize='20')
    plt.yticks(fontsize='20')
    plt.ylabel(metric, fontsize='20')
    plt.grid(True)
    # plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', ncol=1)
    # Legend in one row at the bottom
    plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize='20')
    plt.tight_layout()
    plt.savefig(
        f"C100Graphs/10_100pSplits/Model_Families/all_model_family_performance_{metric}.png",
        dpi=300)
    #plt.show()


def plot_individual_family_performance_c100(jsonList, family_name, metric):
    x_splits = sorted([int(k) for k in jsonList.keys()])  # [10, 20, ..., 100]
    model_scores = {}

    for split in map(str, x_splits):
        family_data = jsonList.get(split, {}).get(family_name.upper())
        if family_data:
            for model in family_data.get('models', []):
                name = model['name']
                value = model.get(metric)
                if name not in model_scores:
                    model_scores[name] = []
                model_scores[name].append(value)
        else:
            # If the family wasn't present at this split, pad None or previous value
            for model in model_scores:
                model_scores[model].append(None)
    # Plotting
    plt.figure(figsize=(12, 6))
    for model_name, values in model_scores.items():
        plt.plot(x_splits, values, marker='o', label=model_name)

    plt.title(
        f"{family_name} family of models - {metric} over Training data volume splits for CIFAR100")
    plt.xticks(x_splits, [f"{x}%" for x in x_splits])
    plt.xlabel("Training Data Split (%)")
    plt.ylabel(f"{metric} accuracy%")
    plt.grid(True)
    plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3)
    plt.tight_layout()

    plt.savefig(f"C100Graphs/10_100pSplits/Model_Families/{family_name}_{metric}_performance.png",
                dpi=300)
    # plt.show()

def plot_individual_family_performance_c100_classSplit(jsonList, family_name, metric):
    x_splits = sorted([int(k) for k in jsonList.keys()])  # [10, 20, ..., 100]
    model_scores = {}

    for split in map(str, x_splits):
        family_data = jsonList.get(split, {}).get(family_name.upper())
        if family_data:
            for model in family_data.get('models', []):
                name = model['name']
                value = model.get(metric)
                if name not in model_scores:
                    model_scores[name] = []
                model_scores[name].append(value)
        else:
            # If the family wasn't present at this split, pad None or previous value
            for model in model_scores:
                model_scores[model].append(None)
    # Plotting
    plt.figure(figsize=(12, 6))
    for model_name, values in model_scores.items():
        plt.plot(x_splits, values, marker='o', label=model_name)

    plt.title(
        f"{family_name} family of models - {metric} over available classes during GHN-3 training for CIFAR100")
    plt.xticks(x_splits, [f"{x}" for x in x_splits])
    plt.xlabel("Available classes during GHN-3 training")
    plt.ylabel(f"{metric} accuracy%")
    plt.grid(True)
    plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3)
    plt.tight_layout()

    plt.savefig(f"C100Graphs/ClassSplits/Model_Families/{family_name}_{metric}_performance.png",
                dpi=300)

def plot_family_performance_c100_classSplit(jsonList, metric='averageTop1',
                                 title='Model Family Performance vs Available Classes for Training'):
    x_splits = sorted([int(k) for k in jsonList.keys()])  # ['10', ..., '100'] → [10, ..., 100]
    family_metrics = {}

    # Assign a unique color to each family

    # Collect data: {family: [metric_at_10, metric_at_20, ..., metric_at_100]}
    for split in map(str, x_splits):
        split_data = jsonList[split]
        for family, stats in split_data.items():
            if family not in family_metrics:
                family_metrics[family] = []
            family_metrics[family].append(stats.get(metric, 0))  # default to 0 if missing

    num_families = len(family_metrics)
    color_map = plt.get_cmap('tab20',
                             num_families)
    family_list = sorted(family_metrics.keys())
    # colors = {family: color_map(i) for i, family in enumerate(family_list)}

    # Plotting
    plt.figure(figsize=(12, 8))
    # for family, values in family_metrics.items():
    #     plt.plot(x_splits, values, marker='o', label=family)
    for i in family_list:
        # plt.plot(x_splits, family_metrics[i], marker='o', label=i, color=colors[i])
        plt.plot(x_splits, family_metrics[i], marker='o', label=i)

    plt.title(title, fontsize='20')
    plt.xticks(x_splits, [f"{x}" for x in x_splits], fontsize='20')
    plt.xlabel("Available Classes during Training", fontsize='20')
    plt.yticks(fontsize='20')
    plt.ylabel(metric, fontsize='20')
    plt.grid(True)
    # plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', ncol=1)
    # Legend in one row at the bottom
    plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize='20')
    plt.tight_layout()
    plt.savefig(
        f"C100Graphs/ClassSplits/Model_Families/all_model_family_performance_{metric}.png",
        dpi=300)
    #plt.show()

def plot_family_performance_c10_classSplit(jsonList, metric='averageTop1',
                                 title='Model Family Performance vs Available Classes for Training'):
    x_splits = sorted([int(k) for k in jsonList.keys()])  # ['10', ..., '100'] → [10, ..., 100]
    family_metrics = {}

    # Assign a unique color to each family

    # Collect data: {family: [metric_at_10, metric_at_20, ..., metric_at_100]}
    for split in map(str, x_splits):
        split_data = jsonList[split]
        for family, stats in split_data.items():
            if family not in family_metrics:
                family_metrics[family] = []
            family_metrics[family].append(stats.get(metric, 0))  # default to 0 if missing

    num_families = len(family_metrics)
    color_map = plt.get_cmap('tab20',
                             num_families)
    family_list = sorted(family_metrics.keys())
    # colors = {family: color_map(i) for i, family in enumerate(family_list)}

    # Plotting
    plt.figure(figsize=(12, 8))
    # for family, values in family_metrics.items():
    #     plt.plot(x_splits, values, marker='o', label=family)
    for i in family_list:
        # plt.plot(x_splits, family_metrics[i], marker='o', label=i, color=colors[i])
        plt.plot(x_splits, family_metrics[i], marker='o', label=i)

    plt.title(title, fontsize='20')
    plt.xticks(x_splits, [f"{x}" for x in x_splits], fontsize='20')
    plt.xlabel("Available Classes during Training", fontsize='20')
    plt.yticks(fontsize='20')
    plt.ylabel(metric, fontsize='20')
    plt.grid(True)
    # plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', ncol=1)
    # Legend in one row at the bottom
    plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize='20')
    plt.tight_layout()
    plt.savefig(
        f"C10Graphs/ClassSplits/Model_Families/all_model_family_performance_{metric}.png",
        dpi=300)
    # plt.show()

def build_model_table(json_data, metric='averageTop5'):
    # Create a DataFrame from the JSON data
    # Collect data with family, data split, and accuracies
    data = []
    for split, percentage_data in json_data.items():  # split = "10%", "20%", etc.
        for family, stats in percentage_data.items():
            average_top5 = stats.get(metric, 0)  # default to 0 if missing

            data.append({
                'Family': family,
                'Split': split,
                'AvgTop5': average_top5
            })

    df = pd.DataFrame(data)

    # Pivot so that each split becomes a column
    pivot_df = df.pivot_table(
        index='Family',
        columns='Split',
        values='AvgTop5',
        aggfunc='mean'  # in case there are duplicates
    )

    # Optional: sort columns numerically if splits are like "10", "20", etc.
    pivot_df = pivot_df.reindex(sorted(pivot_df.columns, key=lambda x: int(x.strip('%'))), axis=1)

    return pivot_df


def parseToJson(filename):
    '''
    Method to parse the clean logs to a json object for graph generation
    Args:
        filename: Cleaned output logs

    Returns: Json object with statistics

    '''
    lines = read_file_blocks(filename)
    family_scores = defaultdict(lambda: {
        'top1': [],
        'top5': [],
        'models': []  # each entry will be a dict: {'name': ..., 'top1': ..., 'top5': ...}
    })

    for line in lines:
        parts = line.strip().split('\n')
        if not parts or "results" in parts[0]:
            continue
        try:
            model = parts[0].split(':')[1].split(' with')[0].strip().lower()
            metrics_match = re.search(r"top1=([\d.]+), top5=([\d.]+).*?time=([\d.]+)", parts[2])
            if not metrics_match:
                continue
            top1 = float(metrics_match.group(1))
            top5 = float(metrics_match.group(2))

            family = get_model_family(model)
            if (family == "UNKNOWN"):
                continue
            family_scores[family]['top1'].append(top1)
            family_scores[family]['top5'].append(top5)
            family_scores[family]['models'].append({
                'name': model,
                'top1': top1,
                'top5': top5
            })
        except Exception as e:
            print(f"Skipping line due to error: {e}")
            continue

    json_data = {}
    for family, indvModel in family_scores.items():
        if indvModel['top1'] and indvModel['top5']:
            avg_top1 = sum(indvModel['top1']) / len(indvModel['top1'])
            avg_top5 = sum(indvModel['top5']) / len(indvModel['top5'])
            json_data[family] = {
                "averageTop1": round(avg_top1, 3),
                "averageTop5": round(avg_top5, 3),
                "models": indvModel['models']  # already in matching order
            }
    return json_data


# Lot of repeated code for generating graphs, logic stays same the cosmetic details such as
# labels, legends, etc. differ.
filenamesC100 = [
    'C100Outputs/c100-10p.txt',
    'C100Outputs/c100-20p.txt',
    'C100Outputs/c100-30p.txt',
    'C100Outputs/c100-40p.txt',
    'C100Outputs/c100-50p.txt',
    'C100Outputs/c100-60p.txt',
    'C100Outputs/c100-70p.txt',
    'C100Outputs/c100-80p.txt',
    'C100Outputs/c100-90p.txt',
    'C100Outputs/c100-100p.txt',
]
filenamesC10 = [
    'C10Outputs/c10_10p.txt',
    'C10Outputs/c10_20p.txt',
    'C10Outputs/c10_30p.txt',
    'C10Outputs/c10_40p.txt',
    'C10Outputs/c10_50p.txt',
    'C10Outputs/c10_60p.txt',
    'C10Outputs/c10_70p.txt',
    'C10Outputs/c10_80p.txt',
    'C10Outputs/c10_90p.txt',
    'C10Outputs/c10_100p.txt',
]
filenamesC100ClassSplits = [
    ('25','C100Outputs/c100-25c.txt'),
    ('50','C100Outputs/c100-50c.txt'),
    ('75','C100Outputs/c100-75c.txt'),
    ('100','C100Outputs/c100-100c.txt')
]
filenamesC10ClassSplits = [
    ('5', 'C10Outputs/c10_5c.txt'), # 5 classes
    ('7', 'C10Outputs/c10_7c.txt'), # 7 classes
    ('10', 'C10Outputs/c10_10c.txt') # 10 classes
]

jsonListC10 = {}
for i, filename in enumerate(filenamesC10):
    json_data = parseToJson(filename)
    if i == len(filenamesC10) - 1:
        jsonListC10[f'100'] = json_data
    else:
        jsonListC10[f'{(i + 1) * 10}'] = json_data

jsonListC100 = {}
for i, filename in enumerate(filenamesC100):
    json_data = parseToJson(filename)
    if i == len(filenamesC100) - 1:
        jsonListC100[f'100'] = json_data
    else:
        jsonListC100[f'{(i + 1) * 10}'] = json_data



jsonListC100ClassSplit = {}
for i, filename in enumerate(filenamesC100ClassSplits):
    json_data = parseToJson(filename[1])
    jsonListC100ClassSplit[filename[0]] = json_data



jsonListC10ClassSplit = {}
for i, filename in enumerate(filenamesC10ClassSplits):
    json_data = parseToJson(filename[1])
    jsonListC10ClassSplit[filename[0]] = json_data

# For CIFAR-10
plot_family_performance_c10(jsonListC10, metric='averageTop1',
                            title="CIFAR10 : Average Top1 Performance for Model Family vs "
                                  "Training data volume")
plot_family_performance_c10(jsonListC10, metric='averageTop5',
                            title="CIFAR10 : Average Top5 Performance for Model Family vs "
                                  "Training data volume")

for family in modelFamilies:
    plot_individual_family_performance_c10(jsonListC10, family, 'top1')
    plot_individual_family_performance_c10(jsonListC10, family, 'top5')

df_c10_avgTop5 = build_model_table(jsonListC10, metric='averageTop5')
df_c10_avgTop5.to_csv('CIFAR10_AvgTop5_Model_Performance_Table.csv')

df_c10_avgTop1 = build_model_table(jsonListC10, metric='averageTop1')
df_c10_avgTop1.to_csv('CIFAR10_AvgTop1_Model_Performance_Table.csv')

# For CIFAR-100
plot_family_performance_c100(jsonListC100, metric='averageTop1', title="CIFAR100 : Average Top1 "
                                                                       "Performance for Model "
                                                                       "Family vs Training data "
                                                                       "volume")
plot_family_performance_c100(jsonListC100, metric='averageTop5', title="CIFAR100 : Average Top5 "
                                                                        "Performance for Model "
                                                                        "Family vs Training data "
                                                                        "volume")
for family in modelFamilies:
    plot_individual_family_performance_c100(jsonListC100, family, 'top1')
    plot_individual_family_performance_c100(jsonListC100, family, 'top5')

df_c100_avgTop5 = build_model_table(jsonListC100, metric='averageTop5')
df_c100_avgTop5.to_csv('CIFAR100_AvgTop5_Model_Performance_Table.csv')

df_c100_avgTop1 = build_model_table(jsonListC100, metric='averageTop1')
df_c100_avgTop1.to_csv('CIFAR100_AvgTop1_Model_Performance_Table.csv')

# For C100 class split
plot_family_performance_c100_classSplit(jsonListC100ClassSplit, metric='averageTop1', title="CIFAR100 : Average Top1 "
                                                                       "Performance for Model "
                                                                       "Family vs Class Splits")
plot_family_performance_c100_classSplit(jsonListC100ClassSplit, metric='averageTop5', title="CIFAR100 : Average Top5 "
                                                                        "Performance for Model "
                                                                        "Family vs Class Splits")
df_c100_classSplits_avgTop1 = build_model_table(jsonListC100ClassSplit, metric='averageTop1')
df_c100_classSplits_avgTop1.to_csv('CIFAR100_AvgTop1_Model_Performance_ClassSplits_Table.csv')
df_c100_classSplits_avgTop5 = build_model_table(jsonListC100ClassSplit, metric='averageTop5')
df_c100_classSplits_avgTop5.to_csv('CIFAR100_AvgTop5_Model_Performance_ClassSplits_Table.csv')
for family in modelFamilies:
    plot_individual_family_performance_c100_classSplit(jsonListC100ClassSplit, family, 'top1')
    plot_individual_family_performance_c100_classSplit(jsonListC100ClassSplit, family, 'top5')

# # For C10 class split
plot_family_performance_c10_classSplit(jsonListC10ClassSplit, metric='averageTop1', title="CIFAR10 : Average Top1 "
                                                                       "Performance for Model "
                                                                       "Family vs Class Splits")
plot_family_performance_c10_classSplit(jsonListC10ClassSplit, metric='averageTop5', title="CIFAR10 : Average Top5 "
                                                                        "Performance for Model "
                                                                        "Family vs Class Splits")
df_c10_classSplits_avgTop1 = build_model_table(jsonListC10ClassSplit, metric='averageTop1')
df_c10_classSplits_avgTop1.to_csv('CIFAR10_AvgTop1_Model_Performance_ClassSplits_Table.csv')
df_c10_classSplits_avgTop5 = build_model_table(jsonListC10ClassSplit, metric='averageTop5')
df_c10_classSplits_avgTop5.to_csv('CIFAR10_AvgTop5_Model_Performance_ClassSplits_Table.csv')
for family in modelFamilies:
    plot_individual_family_performance_c10_classSplit(jsonListC10ClassSplit, family, 'top1')
    plot_individual_family_performance_c10_classSplit(jsonListC10ClassSplit, family, 'top5')