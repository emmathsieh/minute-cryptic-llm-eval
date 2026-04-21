import pandas as pd
import numpy as np
import glob
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load annotations
annotations_df = pd.read_csv('minute_cryptic_complete_annotations.xlsx - annotations.csv')

# Load all model detailed results and combine them
results_files = glob.glob('*_detailed_results.csv')
results_df = pd.concat([pd.read_csv(f) for f in results_files], ignore_index=True)

# Merge results with annotations (matching on the clue string)
results_df = results_df.rename(columns={'clue': 'Clue'})
merged = pd.merge(results_df, annotations_df, on='Clue', how='left')

# Indicator type
indicator_cols = [
    'Is_Anagram', 'Is_Reversal', 'Is_Hidden', 'Is_Homophone', 'Is_Container',
    'Is_Positional', 'Is_Deletion', 'Is_Selection', 'Is_Other', 'Is_Synonym_or_Sub',
    'Is_AndLit', 'Is_Rebus'
]

indicator_acc = []
for col in indicator_cols:
    subset = merged[merged[col] == 1]
    if len(subset) > 0:
        acc = subset['is_correct'].mean()
        indicator_acc.append({'Indicator': col, 'Accuracy': acc, 'Count': len(subset)})

indicator_df = pd.DataFrame(indicator_acc).sort_values('Accuracy', ascending=False)
indicator_df.to_csv('indicator_accuracy.csv', index=False)

# Uses synonym/sub in fodder?
syn_acc = merged.groupby('Is_Synonym_or_Sub')['is_correct'].agg(['mean', 'count']).reset_index()
syn_acc.to_csv('synonym_substitution_accuracy.csv', index=False)

# Clues with "?"
merged['Has_Question_Mark'] = merged['Clue'].str.contains(r'\?', na=False)
qm_acc = merged.groupby('Has_Question_Mark')['is_correct'].agg(['mean', 'count']).reset_index()
qm_acc.to_csv('question_mark_accuracy.csv', index=False)

# Human Par
def get_hint_count(cond):
    """Maps the experimental condition to the number of hints provided."""
    if cond == 'clue_only': return 0
    elif cond in ['clue_def', 'clue_fodder', 'clue_ind']: return 1
    elif cond in ['clue_def_fodder', 'clue_def_ind', 'clue_fodder_ind']: return 2
    elif cond == 'clue_def_fodder_ind': return 3
    return 4

merged['Hint_Count'] = merged['condition'].apply(get_hint_count)

def calc_llm_par(group):
    """Calculates the minimum hints required for the model to get it right."""
    correct_rows = group[group['is_correct'] == True]
    if len(correct_rows) > 0:
        min_hints = correct_rows['Hint_Count'].min()
        return min_hints
    else:
        return 4

llm_par_df = merged.groupby(['clue_index', 'Clue', 'model', 'Community Par']).apply(calc_llm_par).reset_index(name='LLM_Par')
par_comparison = llm_par_df.groupby('Community Par')['LLM_Par'].agg(['mean', 'count']).reset_index()
par_comparison.to_csv('par_comparison.csv', index=False)

# Cosine similarity to human
def calculate_similarity(row):
    """Calculates Character n-gram TF-IDF cosine similarity."""
    try:
        docs = [str(row['Definition']), str(row['Answer'])]
        tfidf = TfidfVectorizer(analyzer='char_wb', ngram_range=(2,3)).fit_transform(docs)
        return cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
    except:
        return 0.0

annotations_df['Def_Ans_Cos_Sim'] = annotations_df.apply(calculate_similarity, axis=1)
annotations_df[['Clue', 'Definition', 'Answer', 'Def_Ans_Cos_Sim', 'Is_Synonym_or_Sub']].to_csv('definition_answer_similarity.csv', index=False)

# Day of Week
dow_acc = merged.groupby('Day of Week?')['is_correct'].agg(['mean', 'count']).reset_index()
cats = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
dow_acc['Day of Week?'] = pd.Categorical(dow_acc['Day of Week?'], categories=cats, ordered=True)
dow_acc = dow_acc.sort_values('Day of Week?')
dow_acc.to_csv('day_of_week_accuracy.csv', index=False)

# Number of Letters
length_acc = merged.groupby('Number Letters')['is_correct'].agg(['mean', 'count']).reset_index()
length_acc.to_csv('answer_length_accuracy.csv', index=False)