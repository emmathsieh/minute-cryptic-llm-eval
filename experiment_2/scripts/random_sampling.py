import pandas as pd
import numpy as np

DATASET_PATH = "minute_cryptic_complete_annotations.xlsx"
OUTPUT_PATH = "minute_cryptic_80_sample.xlsx"
SAMPLE_SIZE = 80

def get_missing_status(row):
    missing_f = pd.isna(row['Fodder']) or str(row['Fodder']).strip().upper() == 'NONE'
    missing_i = pd.isna(row['Indicator']) or str(row['Indicator']).strip().upper() == 'NONE'

    if missing_f and missing_i: return 'Missing_Both'
    if missing_f: return 'Missing_Fodder'
    if missing_i: return 'Missing_Indicator'
    return 'Complete'

def get_primary_indicator(row):
    indicator_cols = [
        'Is_Anagram', 'Is_Reversal', 'Is_Hidden', 'Is_Homophone',
        'Is_Container', 'Is_Positional', 'Is_Deletion', 'Is_Selection',
        'Is_Other', 'Is_AndLit', 'Is_Rebus'
    ]
    for col in indicator_cols:
        if pd.notna(row.get(col)) and row.get(col) == 1:
            return col
    return 'No_Indicator'

def generate_stratified_sample():
    print(f"Loading dataset from {DATASET_PATH}...")
    df = pd.read_excel(DATASET_PATH)
    original_len = len(df)

    df['Missing_Status'] = df.apply(get_missing_status, axis=1)
    df['Primary_Indicator'] = df.apply(get_primary_indicator, axis=1)

    df['Stratify_Key'] = df['Missing_Status'] + "_" + df['Primary_Indicator']

    stratum_counts = df['Stratify_Key'].value_counts()
    sample_counts = (stratum_counts / original_len * SAMPLE_SIZE).round().astype(int)

    difference = SAMPLE_SIZE - sample_counts.sum()
    if difference != 0:
        largest_group = sample_counts.idxmax()
        sample_counts[largest_group] += difference

    sampled_rows = []
    for key, count in sample_counts.items():
        if count > 0:
            stratum_df = df[df['Stratify_Key'] == key]
            # random_state=42 guarantees reproducibility for paper
            actual_count = min(count, len(stratum_df))
            sampled_rows.append(stratum_df.sample(n=actual_count, random_state=42))

    sample_df = pd.concat(sampled_rows).sample(frac=1, random_state=42).reset_index(drop=True)
    sample_df = sample_df.drop(columns=['Missing_Status', 'Primary_Indicator', 'Stratify_Key'])

    sample_df.to_excel(OUTPUT_PATH, index=False)

    print("\n--- Sampling Complete ---")
    print(f"Original Dataset: {original_len} clues")
    print(f"Sample Dataset:   {len(sample_df)} clues")
    print(f"\nSaved to: {OUTPUT_PATH}")

if __name__ == "__main__":
    generate_stratified_sample()