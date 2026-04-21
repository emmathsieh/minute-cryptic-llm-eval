import pandas as pd
import json
import os
import re
from tqdm import tqdm

DATASET_PATH = "minute_cryptic_complete_annotations.xlsx"

def format_hint_text(text):
    if pd.isna(text) or str(text).strip().upper() == 'NONE':
        return None
    parts = [p.strip() for p in str(text).split('|')]
    if len(parts) == 1:
        return parts[0]
    else:
        return "[" + ", ".join(f'"{p}"' for p in parts) + "]"

def get_indicator_types(row):
    indicator_cols = [
        'Is_Anagram', 'Is_Reversal', 'Is_Hidden', 'Is_Homophone',
        'Is_Container', 'Is_Positional', 'Is_Deletion', 'Is_Selection',
        'Is_Other', 'Is_AndLit', 'Is_Rebus'
    ]
    types = []
    for col in indicator_cols:
        if pd.notna(row.get(col)) and row.get(col) == 1:
            types.append(col.replace('Is_', ''))
    return types

def build_prompt(clue, definition=None, fodder=None, indicator=None, indicator_types=None, needs_synonym=False):
    system_instruction = (
        "You are an expert cryptic crossword solver. Your task is to solve the given cryptic clue. "
        "A cryptic clue typically contains a straight definition and a wordplay component (which may include fodder and an indicator). "
        "Please reason through the clue step-by-step, explaining how the wordplay leads to the definition. "
        "CRITICAL CONSTRAINT: You must be extremely concise. Keep your step-by-step reasoning strictly under 100 words. "
        "Finally, you MUST output your final answer enclosed in <answer> tags, for example: <answer>EXAMPLE</answer>. "
        "Ensure the answer is in uppercase."
    )

    user_prompt = f"Clue: {clue}\n\n"
    hints = []

    clean_def = format_hint_text(definition)
    if clean_def:
        hints.append(f"- The straight definition is: '{clean_def}'")

    clean_fodder = format_hint_text(fodder)
    if clean_fodder:
        fodder_hint = f"- The wordplay fodder (letters/words to be manipulated) is: '{clean_fodder}'."
        if needs_synonym:
            fodder_hint += " Note: At least one of these fodder components needs to changed to a substitute or a synonym before manipulation."
        hints.append(fodder_hint)

    clean_ind = format_hint_text(indicator)
    if clean_ind:
        ind_hint = f"- The indicators in this clue are '{clean_ind}'."
        if indicator_types and len(indicator_types) > 0:
            types_str = ", ".join(indicator_types)
            ind_hint += f" The types of indicators these words are are [{types_str}]. Keep in mind, you are not given the type of each word specifically; only that these indicator types exist."
        hints.append(ind_hint)

    if hints:
        user_prompt += "Here are some hints to help you solve it:\n" + "\n".join(hints) + "\n\n"

    user_prompt += "Now, let's think step-by-step and solve this."
    return system_instruction, user_prompt

def extract_answer(response_text):
    if not response_text:
        return ""
    match = re.search(r"<answer>\s*(.*?)\s*</answer>", response_text, re.IGNORECASE | re.DOTALL)
    if match:
        ans = match.group(1).strip().upper()
        ans = re.sub(r'[^A-Z]', '', ans)
        return ans
    return ""

def check_accuracy(predicted, actual):
    actual_clean = re.sub(r'[^A-Z]', '', str(actual).upper())
    return predicted == actual_clean

def run_model_evaluation(model_name, call_api_func):
    """
    Main loop that gets called by the individual model scripts.
    Passes the prompts to the injected call_api_func.
    """
    results_file = f"{model_name}_results.jsonl"

    df = pd.read_excel(DATASET_PATH)

    conditions = {
        "clue_only": lambda row: build_prompt(row['Clue']),
        "clue_def": lambda row: build_prompt(row['Clue'], definition=row['Definition']),
        "clue_fodder": lambda row: build_prompt(row['Clue'], fodder=row['Fodder'], needs_synonym=(row.get('Is_Synonym_or_Sub') == 1)),
        "clue_ind": lambda row: build_prompt(row['Clue'], indicator=row['Indicator'], indicator_types=get_indicator_types(row)),
        "clue_def_fodder": lambda row: build_prompt(row['Clue'], definition=row['Definition'], fodder=row['Fodder'], needs_synonym=(row.get('Is_Synonym_or_Sub') == 1)),
        "clue_def_ind": lambda row: build_prompt(row['Clue'], definition=row['Definition'], indicator=row['Indicator'], indicator_types=get_indicator_types(row)),
        "clue_fodder_ind": lambda row: build_prompt(row['Clue'], fodder=row['Fodder'], indicator=row['Indicator'], indicator_types=get_indicator_types(row), needs_synonym=(row.get('Is_Synonym_or_Sub') == 1)),
        "clue_def_fodder_ind": lambda row: build_prompt(row['Clue'], definition=row['Definition'], fodder=row['Fodder'], indicator=row['Indicator'], indicator_types=get_indicator_types(row), needs_synonym=(row.get('Is_Synonym_or_Sub') == 1))
    }

    completed_runs = set()
    if os.path.exists(results_file):
        with open(results_file, 'r') as f:
            for line in f:
                data = json.loads(line)
                if data.get('raw_response') is not None:
                    completed_runs.add(f"{data['clue_index']}_{data['model']}_{data['condition']}")

    with open(results_file, 'a') as outfile:
        for index, row in tqdm(df.iterrows(), total=len(df), desc=f"Processing {model_name}"):
            clue = row['Clue']
            actual_answer = row['Answer']

            for cond_name, prompt_func in conditions.items():
                run_id = f"{index}_{model_name}_{cond_name}"
                if run_id in completed_runs:
                    continue

                sys_prompt, user_prompt = prompt_func(row)

                # use the specific API function passed from the runner script
                response_text = call_api_func(sys_prompt, user_prompt)

                # if response_text is None:
                    # print(f"Skipping save for {run_id} due to API failure.")
                    # continue

                predicted_answer = extract_answer(response_text)
                is_correct = check_accuracy(predicted_answer, actual_answer)

                result_record = {
                    "clue_index": index,
                    "clue": clue,
                    "actual_answer": actual_answer,
                    "model": model_name,
                    "condition": cond_name,
                    "system_prompt": sys_prompt,
                    "user_prompt": user_prompt,
                    "raw_response": response_text,
                    "predicted_answer": predicted_answer,
                    "is_correct": is_correct
                }

                outfile.write(json.dumps(result_record) + "\n")
                outfile.flush()

def compile_results(model_name):
    results_file = f"{model_name}_results.jsonl"
    print(f"Evaluation complete. Check {results_file}")
    if os.path.exists(results_file):
        results_df = pd.read_json(results_file, lines=True)
        accuracy_table = results_df.groupby(['model', 'condition'])['is_correct'].mean().unstack()
        print("\n--- Final Accuracy Matrix (%) ---")
        print((accuracy_table * 100).round(2))

        # csv_filename = f"{model_name}_detailed_results.csv"
        # results_df.to_csv(csv_filename, index=False)
        # print(f"\nExported detailed row-by-row results to {csv_filename}")