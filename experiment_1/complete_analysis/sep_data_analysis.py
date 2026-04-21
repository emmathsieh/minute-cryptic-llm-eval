import pandas as pd
import numpy as np
import glob

# Load annotations
annotations_df = pd.read_csv('minute_cryptic_complete_annotations.xlsx - annotations.csv')

# Load and merge results
results_files = glob.glob('*_detailed_results.csv')
results_df = pd.concat([pd.read_csv(f) for f in results_files], ignore_index=True)
results_df = results_df.rename(columns={'clue': 'Clue'})
merged = pd.merge(results_df, annotations_df, on='Clue', how='left')

# Accuracy Rates by Indicator Type PER MODEL
indicator_cols = [
    'Is_Anagram', 'Is_Reversal', 'Is_Hidden', 'Is_Homophone', 'Is_Container',
    'Is_Positional', 'Is_Deletion', 'Is_Selection', 'Is_Other', 'Is_Synonym_or_Sub',
    'Is_AndLit', 'Is_Rebus'
]

indicator_acc = []
for col in indicator_cols:
    subset = merged[merged[col] == 1]
    if len(subset) > 0:
        grouped = subset.groupby('model')['is_correct'].agg(['mean', 'count']).reset_index()
        grouped['Indicator'] = col
        indicator_acc.append(grouped)

indicator_df = pd.concat(indicator_acc, ignore_index=True)
indicator_df.rename(columns={'mean': 'Accuracy', 'count': 'Count'}, inplace=True)
indicator_df = indicator_df[['model', 'Indicator', 'Accuracy', 'Count']].sort_values(['model', 'Accuracy'], ascending=[True, False])
indicator_df.to_csv('indicator_accuracy_per_model.csv', index=False)

# Synonym/Substitution Impact PER MODEL
syn_acc = merged.groupby(['model', 'Is_Synonym_or_Sub'])['is_correct'].agg(['mean', 'count']).reset_index()
syn_acc.rename(columns={'mean': 'Accuracy', 'count': 'Count'}, inplace=True)
syn_acc.to_csv('synonym_substitution_accuracy_per_model.csv', index=False)

# Question Marks (Cheeky Clues) PER MODEL
merged['Has_Question_Mark'] = merged['Clue'].str.contains(r'\?', na=False)
qm_acc = merged.groupby(['model', 'Has_Question_Mark'])['is_correct'].agg(['mean', 'count']).reset_index()
qm_acc.rename(columns={'mean': 'Accuracy', 'count': 'Count'}, inplace=True)
qm_acc.to_csv('question_mark_accuracy_per_model.csv', index=False)

# LLM Par vs Community Par PER MODEL
def get_hint_count(cond):
    if cond == 'clue_only': return 0
    elif cond in ['clue_def', 'clue_fodder', 'clue_ind']: return 1
    elif cond in ['clue_def_fodder', 'clue_def_ind', 'clue_fodder_ind']: return 2
    elif cond == 'clue_def_fodder_ind': return 3
    return 4

merged['Hint_Count'] = merged['condition'].apply(get_hint_count)

def calc_llm_par(group):
    correct_rows = group[group['is_correct'] == True]
    if len(correct_rows) > 0:
        min_hints = correct_rows['Hint_Count'].min()
        return min_hints
    else:
        return 4

llm_par_df = merged.groupby(['clue_index', 'Clue', 'model', 'Community Par']).apply(calc_llm_par).reset_index(name='LLM_Par')
par_comparison = llm_par_df.groupby(['model', 'Community Par'])['LLM_Par'].agg(['mean', 'count']).reset_index()
par_comparison.rename(columns={'mean': 'Average_LLM_Par', 'count': 'Count'}, inplace=True)
par_comparison.to_csv('par_comparison_per_model.csv', index=False)