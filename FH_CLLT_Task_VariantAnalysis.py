# -*- coding: utf-8 -*-
"""
Created on Thu Aug  7 14:17:54 2025

@author: Olga_
"""

import os
from IPython.display import display

import pandas as pd
import numpy as np

import seaborn as sns
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from matplotlib_venn import venn2
import textwrap

from sklearn.metrics import accuracy_score, recall_score,precision_score,f1_score
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix, precision_recall_curve, ConfusionMatrixDisplay


#%% Load the data 
'''
The VCF file is tab-separated, and I'll use a Python parser that is more tolerant of non-comma-separated files
and use quoting=3 to disable quote parsing '
'''
directory = r'C:\Users\Olga_\OneDrive\Documents\Olga Documents\my projects and summary\showcase tasks\CLLT_BioDA'
os.chdir(directory)
df = pd.read_csv('fh_data_for_test.20250709.csv',sep="\t", engine='python', quoting=3)

df.to_csv("filename.csv", sep="\t", index=False)
df.head()

# add ID to each row since some variant IDs are missing

df.insert(0, "id.numeric", range(len(df)))


# Clean column names
df.columns = df.columns.str.strip('"').str.rstrip('.').str.lower()
print(df.shape)
print(list(df.columns))

# subset the dataset into: 1. Variant-level annotations columns 
#                          2. Genotype for one individual sample at the given variant position.

# Find the index of the last variant annotation column ('gerp.rs')
gerp_index = df.columns.get_loc("gerp.rs")

# Subset the dataset
df_variant_annotations = df.iloc[:, :gerp_index + 1]  # Columns: chromosome to gerp.rs
df_genotypes = df.iloc[:, gerp_index + 1:]            # Columns: sample_

df_genotypes.insert(0, "id.numeric", range(len(df)))  # add id numeric to the genotypes for later use
# create basic untouched datasets and working datasets 

variant_df = df_variant_annotations.applymap(
    lambda x: x.replace('"', '') if isinstance(x, str) else x
)
genotypes_df = df_genotypes.applymap(
    lambda x: x.replace('"', '') if isinstance(x, str) else x
)

df_total = df.applymap(
    lambda x: x.replace('"', '') if isinstance(x, str) else x
)
#%% Data Summary

# Variant Annotations Summary

variant_summary_categorical = variant_df.describe(include='object').transpose()
variant_summary_categorical['all_unique_values'] = variant_df.apply(lambda col: col.dropna().unique().tolist())
variant_summary_categorical['missing_values'] = variant_df.isnull().sum()
variant_summary_categorical['dtype'] = variant_df.dtypes

print("Variant Annotation Summary:\n", variant_summary_categorical.head())


# Genotype Data Summary

genotype_summary = pd.DataFrame({
    'unique_values': genotypes_df.nunique(),
    'missing_values': genotypes_df.isin(["./.", None, pd.NA]).sum(),
    'top': genotypes_df.mode().iloc[0],
    'all_unique_values': genotypes_df.apply(lambda col: col.dropna().unique().tolist()),
    'dtype': genotypes_df.dtypes
})

print("Genotype Columns Summary:\n", genotype_summary.head())

#%% Step 1: Summarize ClinVar Classifications

# Count of each classification type
classification_counts = variant_df['classification'].str.strip('"').value_counts(dropna=False)
print(classification_counts)

# Plot classification distribution  
plt.figure(figsize=(10, 6))
sns.countplot(y='classification', data=variant_df, order=variant_df['classification'].value_counts().index)
plt.title("Variant Count by ClinVar Classification")
plt.tight_layout()
plt.show()


# Create the Grouping (P/LP and B/LB)
variant_df['group'] = variant_df['classification'].map({
    'Pathogenic': 'P/LP',
    'Likely Pathogenic': 'P/LP',
    'Benign': 'B/LB',
    'Likely Benign': 'B/LB'
})

# Filter for just those groups
variant_dfg = variant_df[variant_df['group'].isin(['P/LP', 'B/LB'])].copy()

# Check how many are in each group
print(variant_dfg['group'].value_counts())

# Plot Class Distributions

sns.countplot(data=variant_dfg, x='group')
plt.title("Number of Variants in Each Clinical Group (P/LP vs. B/LB)")
plt.show()



#%% 1.0 Compare Key Features Between Groups
#What are the features that differ the most between P/LP and B/LB variants? How would you explain this difference?

# Ensure features are numeric
for feature in ['allele.frequency', 'sift.score', 'metarnn.score', 'bayesdel.addaf.score']:
    variant_dfg[feature] = pd.to_numeric(variant_dfg[feature], errors='coerce')

### Visualization Section 
# Plot each feature
features = ['allele.frequency', 'sift.score', 'metarnn.score', 'bayesdel.addaf.score']

for feature in features:
    plt.figure(figsize=(8, 6))
    
    sns.boxplot(data=variant_dfg, x='group', y=feature, palette='Set2')
    
    if feature == 'allele.frequency':
        plt.yscale('log')  # Use log scale for allele frequency
        plt.ylabel("Allele Frequency (log scale)")
    else:
        plt.ylabel(feature.replace('.', ' ').title())
    
    plt.title(f"{feature.replace('.', ' ').title()} by Clinical Group")
    plt.tight_layout()
    plt.show()

# Group summary statistics
df_stats = variant_dfg.groupby('group')[features].describe().T

display(df_stats)


#%% Part 2: Genotype Analysis
# 2.0 prepare the data to the analysis 
#Classify a genotype string as: 1) 'homozygous_reference', 2)'heterozygous', 3)'homozygous_alternate'
#As described in the assignment, missing values or unknown genotypes (./.) are assumed to be homozygous_reference.

def classify_genotype(gt):
    if pd.isna(gt) or gt in ['./.', '.', '.|.']:
        return 'homozygous_reference'
    
    
    gt = str(gt).strip()
    
    if gt in ['0/0', '0|0']:
        return 'homozygous_reference'
    elif gt in ['0/1', '1/0', '0|1', '1|0','1/.','./1','1|.','.|1']:
        return 'heterozygous'
    elif gt in ['1/1', '1|1']:
        return 'homozygous_alternate'
    else:
        return 'homozygous_reference'  # Conservative default

# Identify sample columns (exclude variant_id or other metadata)
sample_columns = [col for col in genotypes_df.columns if col != 'id.numeric']

# Apply the classifier function to all sample columns
genotype_class_df = genotypes_df[sample_columns].applymap(classify_genotype)

# Add back the variant_id column
genotype_class_df['id.numeric'] = pd.to_numeric(genotypes_df['id.numeric'])



# Merge back with variant annotation info,
df_merged = variant_df.merge(genotype_class_df, on='id.numeric')
# Keep only 'P/LP', 'B/LB' groups
dfg = df_merged[df_merged['group'].isin(['P/LP', 'B/LB'])].copy()

#%% 2.1 for each variant, how many samples were heterozygous (both alleles reference), and how many homozygous alternate (both alleles alternate)? 
    
# Count Genotype Types per Variant (Q1)

def count_by_type(row, genotype_type):
    return sum(gt == genotype_type for gt in row)

# Count per variant

dfg['heterozygous_count'] = dfg[sample_columns].apply(lambda row: count_by_type(row, 'heterozygous'), axis=1)
dfg['homozygous_alternate_count'] = dfg[sample_columns].apply(lambda row: count_by_type(row, 'homozygous_alternate'), axis=1)
dfg['homozygous_reference_count'] = dfg[sample_columns].apply(lambda row: count_by_type(row, 'homozygous_reference'), axis=1)

# Preview result
dfg[['id.numeric', 'group', 'heterozygous_count', 'homozygous_alternate_count','homozygous_reference_count']].head()


### Visualization Section 
# Pivot for stacked bar
# Prepare data
pivot_df = dfg.set_index(['id.numeric', 'group'])[
    ['heterozygous_count', 'homozygous_alternate_count', 'homozygous_reference_count']
]
pivot_df.columns = ['Heterozygous', 'Homozygous Alternate', 'Homozygous Reference']
pivot_df = pivot_df.reset_index()

# Create a combined label for better x-axis clarity
pivot_df['variant_label'] = pivot_df['id.numeric'].astype(str)
pivot_df = pivot_df.set_index('variant_label')

# Plot
ax = pivot_df[['Heterozygous', 'Homozygous Alternate', 'Homozygous Reference']].plot(
    kind='bar',
    stacked=True,
    figsize=(14, 6),
    color=['#66c2a5', '#fc8d62', '#8da0cb']
)

# Enhance plot
plt.title('Stacked Genotype Class Distribution per Variant')
plt.xlabel('Variant')
plt.ylabel('Sample Count')
plt.xticks(rotation=90, ha='right',fontsize=3.5)
plt.legend(title='Genotype Class', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.show()
 
#%% Determine the number of individuals carrying at least one heterozygous variant classified as pathogenic. Contrast this number with the expected incidence of familial hypercholesterolemia. 
# Count P/LP Heterozygous Carriers (Q2)

# Filter to only pathogenic / likely pathogenic variants
dfg_plp = dfg[dfg['group'] == 'P/LP']

# A mask where each cell is True if the genotype is heterozygous
heterozygous_mask = dfg_plp[sample_columns] == 'heterozygous'
homozygous_alt_mask = dfg_plp[sample_columns] == 'homozygous_alternate'

# For each sample, check if they have any heterozygous P/LP variant
sample_has_heterozygous = heterozygous_mask.any(axis=0)
sample_has_homozygous_alt = homozygous_alt_mask.any(axis=0)

# Individual types
individual_is_homozygous_carrier = sample_has_homozygous_alt
individual_is_heterozygous_only_carrier = sample_has_heterozygous & ~sample_has_homozygous_alt
individual_is_non_carrier = ~(sample_has_heterozygous | sample_has_homozygous_alt)

# Counts
num_homozygous_carriers = individual_is_homozygous_carrier.sum()
num_heterozygous_only_carriers = individual_is_heterozygous_only_carrier.sum()
num_non_carriers = individual_is_non_carrier.sum()

total_individuals = len(sample_columns)

# Output
print(f"Total individuals: {total_individuals}")
print(f"Number of homozygous alternate P/LP carriers: {num_homozygous_carriers}")
print(f"Number of heterozygous-only P/LP carriers: {num_heterozygous_only_carriers}")
print(f"Number of non-carriers: {num_non_carriers}")




######  Visualization Section

labels = [
    'Homozygous P/LP Carriers',
    'Heterozygous-only P/LP Carriers',
    'Non-carriers'
]
sizes = [num_homozygous_carriers, num_heterozygous_only_carriers, num_non_carriers]
colors = ['firebrick', 'steelblue', 'lightgray']
explode = (0.05, 0.05, 0)

# Create the pie chart
plt.figure(figsize=(6, 6))
plt.pie(
    sizes,
    labels=labels,
    colors=colors,
    explode=explode,
    autopct='%1.1f%%',
    startangle=90,
    counterclock=False,
    textprops={'fontsize': 10}
)

plt.title('Distribution of Individuals by P/LP Genotype Carrier Status\n(Total: 286)', fontsize=12)
plt.tight_layout()
plt.show()


#%% Spep 3:Pathogenicity Prediction 
# The P/LP vs B/LB variant in relation to sift, metarnn, bayesdel.Addaf scores are already examined for step 1, see the related part.  
# This section will be divided into three parts for each subquestion 

######################### Data preparation and processing for Step 3 

score_columns = ['sift.score', 'metarnn.score', 'bayesdel.addaf.score']
dfg_subs_varType =dfg[['id.numeric','sequence.ontology.combined','effect.combined', 'sift.score','metarnn.score','bayesdel.addaf.score', 'group']] #Working directory for this part

# Function to clean and parse score strings into a list of floats
#Parses score strings like '0.5', '0.6,1.0', '0.54', '0.77' into a list of floats.
#Returns None if no valid numeric values are found.

def parse_score_string(value):
    if pd.isna(value):
        return None
    # Split on commas, strip whitespace, filter out blanks, and try to convert to float
    parts = [x.strip() for x in str(value).split(',') if x.strip() != '']
    
    nums = []
    for x in parts:
        try:
            nums.append(float(x))
        except ValueError:
            continue

    return nums if nums else None


# Apply parser to each score column
for col in score_columns:
    parsed_col = f"{col}.parsed"
    mean_col = f"{col}.mean"
    dfg_subs_varType[parsed_col] = dfg_subs_varType[col].apply(parse_score_string)

    # Parse the raw string into a list of floats
    dfg_subs_varType[parsed_col] = dfg_subs_varType[col].apply(parse_score_string)
    
    # Compute the mean of the valid values
    dfg_subs_varType[mean_col] = dfg_subs_varType[parsed_col].apply(lambda x: sum(x)/len(x) if x else None)

# Count how many rows are missing valid scores 
# !! I used mean as a numeric value in cases of arrays!!
missing_counts = dfg_subs_varType[[f"{col}.parsed" for col in score_columns]].applymap(lambda x: x is None).sum()  
missing_percent = (missing_counts/len(dfg_subs_varType))*100
# Print the missing count summary

# Create summary DataFrame
missing_summary = pd.DataFrame({
    'Missing Count': missing_counts,
    'Missing %': missing_percent.round(1)
})

# Display the summary
print(missing_summary)

######  Visualization Section

# Create a figure to display the summary table
fig, ax = plt.subplots(figsize=(6, 2))
ax.axis('off')
# Create the table
table = ax.table(
    cellText = missing_summary.reset_index().values,
    colLabels = ['Score', 'Missing Count', 'Missing% %'],
    cellLoc ='center',
    loc = 'center',
    colColours = ["lightgray"] * 3
)

# Style and display
table.scale(1, 1.5)
plt.title('Missing Score Summary', pad=20)
plt.tight_layout()
plt.show()

#%% ## Q 3.0 Missing Score Characterization
### number of missing values by variant type that includes effect type (LOF, Missense) and sequence.ontology.combined that includes the sequence change
## 3.0. compare between effect type and sequence.ontology.combined regarding the information


# Group and count
grouped = dfg_subs_varType.groupby(['sequence.ontology.combined', 'effect.combined']).size().reset_index(name='count')

# Create a cross-tabulation
heatmap_data = pd.crosstab(dfg['sequence.ontology.combined'], dfg['effect.combined'])

######  Visualization Section

#Plot heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(heatmap_data, annot=True, fmt='d', cmap='YlGnBu')
plt.title('Co-occurrence of Sequence Ontology and Variant Effect')
plt.xlabel('Effect Combined')
plt.ylabel('Sequence Ontology Combined')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

#%% Q 3.1. Characterize variants with missing pathogenicity predictions – are there specific types of variants more likely to have available prediction scores?

groupings = ['effect.combined', 'sequence.ontology.combined']

for group_col in groupings:
    # Calculate missing values per group
    missing_by_type = dfg_subs_varType.groupby(group_col)[score_columns].apply(lambda df: df.isna().sum())

    # Total number of variants per group
    total_by_type = dfg_subs_varType[group_col].value_counts().rename("total_variants")

    # Merge and calculate % missing
    missing_percent_table = missing_by_type.merge(total_by_type, left_index=True, right_index=True)
    for score in score_columns:
        missing_percent_table[f'%_missing_{score}'] = (missing_percent_table[score] / missing_percent_table['total_variants']) * 100

    # Subset only percentage columns for heatmap
    heatmap_data = missing_percent_table[[f'%_missing_{score}' for score in score_columns]].round(1)

######  Visualization Section

    # Plot heatmap
    plt.figure(figsize=(10, max(4, 0.4 * len(heatmap_data))))
    sns. heatmap(
        heatmap_data,
        annot=True,
        fmt=".1f",
        cmap="coolwarm",
        cbar_kws={'label': '% Missing'}
    )
    
    plt.title(f'% Missing Scores by {group_col}')
    plt.xlabel('Score')
    plt.ylabel(group_col)
    plt.xticks(rotation=45,ha='right')
    plt.yticks(rotation=0, fontsize=12)  # Increase font size for clarity
    plt.tight_layout()
    plt.show()


#%% Q 3.2. What is the best prediction score in your opinion? Describe how you reached that conclusion

# Calculator metrics

# Ensure binary labels are mapped
dfg_subs_varType['is_pathogenic'] = dfg_subs_varType['group'].map({'P/LP': 1, 'B/LB': 0})

# Define score columns
score_cols = {
    'SIFT': 'sift.score.mean',
    'MetaRNN': 'metarnn.score.mean',
    'BayesDel': 'bayesdel.addaf.score.mean'
}

# CHANGED: default thresholds per score (domain-appropriate)
# SIFT: lower = more damaging → default cutoff 0.05 (≤ 0.05 = pathogenic)
# MetaRNN: higher = more pathogenic → default 0.5
# BayesDel AddAF: higher = more deleterious → default 0.0
default_thresholds = {'SIFT': 0.05, 'MetaRNN': 0.5, 'BayesDel': 0.0}

# CHANGED: direction per score for applying the threshold
# Use 'le' for SIFT (≤ means pathogenic), 'ge' for MetaRNN and BayesDel (≥ means pathogenic)
dir_map = {'SIFT': 'le', 'MetaRNN': 'ge', 'BayesDel': 'ge'}

metrics_list = []
roc_curves = {}
conf_matrices = {}

# Evaluation
for name, col in score_cols.items():
    df_valid = dfg_subs_varType[[col, 'is_pathogenic']].dropna()
    y_true = df_valid['is_pathogenic']
    y_score = df_valid[col]

    # AUC and ROC (kept for reference/plots)
    auc = roc_auc_score(y_true, y_score)
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    roc_curves[name] = (fpr, tpr, auc)

    # CHANGED: use DEFAULT threshold instead of Youden's J
    thr = default_thresholds[name]
    if dir_map[name] == 'ge':
        y_pred = (y_score >= thr).astype(int)
    else:  # 'le' (SIFT)
        y_pred = (y_score <= thr).astype(int)

    # Confusion-matrix-derived metrics
    acc = accuracy_score(y_true, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    prec = precision_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    conf_matrices[name] = confusion_matrix(y_true, y_pred)

    metrics_list.append({
        'Score': col,
        'Threshold (default)': thr,              # CHANGED: show the threshold used
        'Accuracy': round(acc, 3),
        'Sensitivity': round(sens, 3),
        'Specificity': round(spec, 3),
        'Precision': round(prec, 3),
        'F1-score': round(f1, 3),
        'AUC': round(auc, 3)                     # (AUC independent of threshold)
    })

# Create summary DataFrame
metrics_df = pd.DataFrame(metrics_list)
display(metrics_df)

######  Visualization Section

# Grouped barplot of metrics
plt.figure(figsize=(10, 6))
metrics_melted = metrics_df.melt(id_vars='Score', var_name='Metric', value_name='Value')
# Optional: exclude Threshold from the grouped bars to keep 0–1 scale clean
metrics_melted = metrics_melted[metrics_melted['Metric'].isin(['Accuracy','Sensitivity','Specificity','Precision','F1-score','AUC'])]
sns.barplot(data=metrics_melted, x='Metric', y='Value', hue='Score')
plt.title("Comparison of Prediction Scores by Metric (Default Thresholds)")
plt.ylim(0, 1)
plt.tight_layout()
plt.show()

# Confusion matrices
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (name, cm) in zip(axes, conf_matrices.items()):
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False)
    ax.set_title(f"Confusion Matrix: {name} (default)")
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
plt.tight_layout()
plt.show()

# ROC curves (unchanged; threshold-agnostic)
plt.figure(figsize=(8, 6))
for name, (fpr, tpr, auc) in roc_curves.items():
    plt.plot(fpr, tpr, label=f'{name} (AUC = {auc:.2f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves for Pathogenicity Scores')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

#%% 3.3 Given your selected prediction score, come up with an optimal threshold that separates B/LB from P/LP variants. Use metrics such as accuracy, sensitivity, and specificity to support your decision.

# Print BayesDel summary
bayesdel_row = metrics_df[metrics_df['Score'] == 'bayesdel.addaf.score.mean']
print(bayesdel_row.to_string(index=False))

# Extract BayesDel data
col = 'bayesdel.addaf.score.mean'
df_valid = dfg_subs_varType[[col, 'is_pathogenic']].dropna()
y_true = df_valid['is_pathogenic']
y_score = df_valid[col]
fpr, tpr, thresholds = roc_curve(y_true, y_score)

# Find best threshold
j_scores = tpr - fpr
best_idx = j_scores.argmax()
best_thresh = thresholds[best_idx]

# Plot ROC curve
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f'BayesDel (AUC = {roc_auc_score(y_true, y_score):.2f})', color='green')
plt.plot([0, 1], [0, 1], 'k--', label='Chance')

# Mark best threshold
plt.scatter(fpr[best_idx], tpr[best_idx], color='red', s=100, label=f'Best Threshold = {best_thresh:.2f}')
plt.text(fpr[best_idx] + 0.03, tpr[best_idx] - 0.05, f'Threshold = {best_thresh:.2f}', color='red')

plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('BayesDel ROC Curve with Best Threshold')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Calculate Sensitivity and Specificity for many thresholds
sensitivity = tpr
specificity = 1 - fpr

######  Visualization Section

plt.figure(figsize=(8, 6))
plt.plot(thresholds, sensitivity, label='Sensitivity (TPR)', color='blue')
plt.plot(thresholds, specificity, label='Specificity (1 - FPR)', color='orange')

# Highlight best threshold
plt.axvline(x=best_thresh, color='red', linestyle='--', label=f'Best Threshold = {best_thresh:.2f}')
plt.xlabel('Threshold')
plt.ylabel('Score')
plt.title('Sensitivity and Specificity vs Threshold (BayesDel)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


#%% Step 4: Implement knowledge
# - Based on the entire analysis, suggest 2-3 variants that merit further clinical validation that were not marked by ClinVar as P/LP. Justify your choices using the available information

additional_info_dfg = dfg[['id.numeric','gene.names','variant.id']]
dfg_subs_varType = dfg_subs_varType.merge(additional_info_dfg, on='id.numeric', how='left')

# Use the selected score and best threshold
score_col = 'bayesdel.addaf.score.mean'
#threshold = 0.02  # Based on previous step
threshold = (dfg_subs_varType[score_col] >= 0) & (dfg_subs_varType[score_col] <= 0.02)

#Identify variants *not* marked P/LP, but predicted pathogenic
candidates = dfg_subs_varType[
    (dfg_subs_varType['group'] != 'P/LP') &  # & threshold not already known pathogenic
    (dfg_subs_varType[score_col] <= threshold)  # predicted pathogenic
    #dfg_subs_varType.loc[threshold].copy()
]




# Sort by most extreme (i.e., lowest) scores
top_candidates = candidates.sort_values(by=score_col).head(3)


# Display suggested variants
display(top_candidates[['id.numeric','gene.names','variant.id','bayesdel.addaf.score.mean','group']])

######  Visualization Section

# # Select the top variants
# top_variants = dfg_subs_varType.loc[[85, 129, 20], [
#     'gene.names', 'variant.id', 
#     'sequence.ontology.combined', 'effect.combined',
#     'sift.score.mean', 'metarnn.score.mean', 'bayesdel.addaf.score.mean',
#     'group'
# ]]

# # Rename columns for clarity in plot
# top_variants.columns = [
#     'Gene', 'Variant ID', 
#     'Sequence Ontology', 'Effect',
#     'SIFT Score', 'MetaRNN Score', 'BayesDel Score',
#     'ClinVar Group'
# ]

# # Plot as a styled table
# fig, ax = plt.subplots(figsize=(12, 2 + len(top_variants)))
# ax.axis('off')

# table = ax.table(
#     cellText=top_variants.values,
#     colLabels=top_variants.columns,
#     loc='center',
#     cellLoc='center',
#     colColours=['lightgray'] * len(top_variants.columns)
# )

# table.auto_set_font_size(False)
# table.set_fontsize(10)
# table.scale(1.2, 1.5)
# plt.title("Top Candidate Variants for Clinical Validation", fontsize=14, pad=20)
# plt.tight_layout()
# plt.show()

#%% Footnote
print(' Task completed successfully! BayesDel scores conquered, thresholds tamed, and plots polished')
print(' Had fun diving into variant prediction no variants were harmed in the making of this analysis :-)') 
