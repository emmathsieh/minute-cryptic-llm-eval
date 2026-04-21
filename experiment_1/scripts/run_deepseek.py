from dotenv import load_dotenv
import os
import time
import openai
from openai import OpenAI, RateLimitError
from shared_logic import run_model_evaluation, compile_results

# setup
load_dotenv()
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "your-deepseek-key")
client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com")
MODEL_NAME = "deepseek-chat"

def call_deepseek(system_prompt, user_prompt, max_retries=8):
    TIMEOUT_SECONDS = 60.0
    base_delay = 5.0

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.2,
                max_tokens=1500,
                # max_tokens=8192,
                timeout=TIMEOUT_SECONDS
            )
            return response.choices[0].message.content

        except (RateLimitError, openai.APITimeoutError, openai.APIConnectionError) as e:
            wait_time = base_delay * (2 ** attempt)
            print(f"\n[!] Connection/Rate limit error for {MODEL_NAME}: {e}. Retrying in {wait_time}s... (Attempt {attempt + 1}/{max_retries})")
            time.sleep(wait_time)
        except Exception as e:
            print(f"\n[!] Unhandled Error calling {MODEL_NAME}: {e}")
            return None

    print(f"\n[!] Max retries reached for {MODEL_NAME}. Skipping prompt.")
    return None

if __name__ == "__main__":
    run_model_evaluation(MODEL_NAME, call_deepseek)
    compile_results(MODEL_NAME)