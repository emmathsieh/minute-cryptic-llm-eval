import pandas as pd
import json
import os
import re
from tqdm import tqdm

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

# model_name = "gpt-4o"
# model_name = "claude-sonnet-4-6"
# model_name = "deepseek-chat"

results_file = f"mini_{model_name}_results.jsonl"
print(f"Evaluation complete. Check {results_file}")

if os.path.exists(results_file):
    results_df = pd.read_json(results_file, lines=True)

    condition_hierarchy = {
        "clue_only": 0,
        "clue_def": 1,
        "clue_fodder": 1,
        "clue_ind": 1,
        "clue_def_fodder": 2,
        "clue_def_ind": 2,
        "clue_fodder_ind": 2,
        "clue_def_fodder_ind": 3
    }

    results_df['complexity'] = results_df['condition'].map(condition_hierarchy)

    results_df = results_df.sort_values(by=['clue_index', 'complexity'])

    initial_count = len(results_df)
    results_df = results_df.drop_duplicates(subset=['clue_index', 'user_prompt'], keep='first')
    final_count = len(results_df)

    print(f"\n[+] Cleaned {initial_count - final_count} redundant rows due to 'NONE' hints.")

    results_df = results_df.drop(columns=['complexity'])

    results_df.to_json(results_file, orient='records', lines=True)

    accuracy_table = results_df.groupby(['model', 'condition'])['is_correct'].mean().unstack()
    print("\n--- Final Accuracy Matrix (%) ---")
    print((accuracy_table * 100).round(2))

    csv_filename = f"{model_name}_detailed_results.csv"
    results_df.to_csv(csv_filename, index=False)
    print(f"\nExported detailed row-by-row results to {csv_filename}")