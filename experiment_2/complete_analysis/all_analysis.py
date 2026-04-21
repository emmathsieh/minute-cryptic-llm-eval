import pandas as pd
import numpy as np
import glob
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load annotations
annotations_df = pd.read_csv('minute_cryptic_80_sample.xlsx - Sheet1.csv')

results_files = glob.glob('*_detailed_results.csv')
results_df = pd.concat([pd.read_csv(f) for f in results_files], ignore_index=True)

# Merge results with annotations
results_df = results_df.rename(columns={'clue': 'Clue'})
merged = pd.merge(results_df, annotations_df, on='Clue', how='left')

# Accuracy Rates by Indicator Type
indicator_cols = [
    'Is_Anagram', 'Is_Reversal', 'Is_Hidden', 'Is_Homophone', 'Is_Container',
    'Is_Positional', 'Is_Deletion', 'Is_Selection', 'Is_Other', 'Is_Synonym_or_Sub',
    'Is_AndLit', 'Is_Rebus'
]

# Overall
overall_ind = []
for col in indicator_cols:
    subset = merged[merged[col] == 1]
    if len(subset) > 0:
        overall_ind.append({'Indicator': col, 'Accuracy': subset['is_correct'].mean(), 'Count': len(subset)})
pd.DataFrame(overall_ind).sort_values('Accuracy', ascending=False).to_csv('exp2_overall_indicator_accuracy.csv', index=False)

# Per Model
model_ind = []
for col in indicator_cols:
    subset = merged[merged[col] == 1]
    if len(subset) > 0:
        grouped = subset.groupby('model')['is_correct'].agg(['mean', 'count']).reset_index()
        grouped['Indicator'] = col
        model_ind.append(grouped)
model_ind_df = pd.concat(model_ind, ignore_index=True).rename(columns={'mean': 'Accuracy', 'count': 'Count'})
model_ind_df[['model', 'Indicator', 'Accuracy', 'Count']].sort_values(['model', 'Accuracy'], ascending=[True, False]).to_csv('exp2_per_model_indicator_accuracy.csv', index=False)

# Synonym/Substitution Impact

# Overall
merged.groupby('Is_Synonym_or_Sub')['is_correct'].agg(['mean', 'count']).reset_index().rename(columns={'mean': 'Accuracy', 'count': 'Count'}).to_csv('exp2_overall_synonym_sub_accuracy.csv', index=False)

# Per Model
merged.groupby(['model', 'Is_Synonym_or_Sub'])['is_correct'].agg(['mean', 'count']).reset_index().rename(columns={'mean': 'Accuracy', 'count': 'Count'}).to_csv('exp2_per_model_synonym_sub_accuracy.csv', index=False)

# Question Marks (Cheeky Clues)
merged['Has_Question_Mark'] = merged['Clue'].str.contains(r'\?', na=False)

# Overall
merged.groupby('Has_Question_Mark')['is_correct'].agg(['mean', 'count']).reset_index().rename(columns={'mean': 'Accuracy', 'count': 'Count'}).to_csv('exp2_overall_question_mark_accuracy.csv', index=False)

# Per Model
merged.groupby(['model', 'Has_Question_Mark'])['is_correct'].agg(['mean', 'count']).reset_index().rename(columns={'mean': 'Accuracy', 'count': 'Count'}).to_csv('exp2_per_model_question_mark_accuracy.csv', index=False)

# LLM Par vs Community (Human) Par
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
        return correct_rows['Hint_Count'].min()
    return 4

llm_par_df = merged.groupby(['clue_index', 'Clue', 'model', 'Community Par']).apply(calc_llm_par).reset_index(name='LLM_Par')

# Overall
llm_par_df.groupby('Community Par')['LLM_Par'].agg(['mean', 'count']).reset_index().rename(columns={'mean': 'Average_LLM_Par', 'count': 'Count'}).to_csv('exp2_overall_par_comparison.csv', index=False)

# Per Model
llm_par_df.groupby(['model', 'Community Par'])['LLM_Par'].agg(['mean', 'count']).reset_index().rename(columns={'mean': 'Average_LLM_Par', 'count': 'Count'}).to_csv('exp2_per_model_par_comparison.csv', index=False)

# Cosine Similarity on Definition vs. Answer
def calculate_similarity(row):
    try:
        docs = [str(row['Definition']), str(row['Answer'])]
        tfidf = TfidfVectorizer(analyzer='char_wb', ngram_range=(2,3)).fit_transform(docs)
        return cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
    except:
        return 0.0

# calculate this just once since it's intrinsic to the clues, not the models
annotations_df['Def_Ans_Cos_Sim'] = annotations_df.apply(calculate_similarity, axis=1)
annotations_df[['Clue', 'Definition', 'Answer', 'Def_Ans_Cos_Sim', 'Is_Synonym_or_Sub']].to_csv('exp2_definition_answer_similarity.csv', index=False)

print("Experiment 2 feature engineering complete. CSVs generated.")