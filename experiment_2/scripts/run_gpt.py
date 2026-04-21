import os
from dotenv import load_dotenv
import time
import openai
from openai import OpenAI, RateLimitError
from mini_shared_logic import run_model_evaluation, compile_results

# setup
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "your-openai-key")
client = OpenAI(api_key=OPENAI_API_KEY)
MODEL_NAME = "gpt-4o"

def call_gpt(system_prompt, user_prompt, max_retries=3):
    # Significantly increased timeout to prevent dropping active, billable requests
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
                timeout=TIMEOUT_SECONDS,
                max_tokens=4096
            )

            # Print token usage to monitor costs locally
            usage = response.usage
            print(f"Tokens used - Input: {usage.prompt_tokens} | Output: {usage.completion_tokens} | Total: {usage.total_tokens}")

            return response.choices[0].message.content

        except RateLimitError:
            wait_time = base_delay * (2 ** attempt)
            print(f"\n[!] Rate limit hit. Retrying in {wait_time}s...")
            time.sleep(wait_time)
        except openai.APITimeoutError:
            print(f"\n[!] Timeout reached. Consider checking if the prompt is too large.")
            # Don't aggressively retry timeouts without a delay, to avoid spamming
            time.sleep(base_delay)
        except openai.APIConnectionError as e:
            print(f"\n[!] Connection Error: {e}")
            time.sleep(base_delay)
        except Exception as e:
            print(f"\n[!] Unexpected Error calling {MODEL_NAME}: {e}")
            return None

    print(f"\n[!] Max retries reached for {MODEL_NAME}. Skipping prompt.")
    return None

if __name__ == "__main__":
    run_model_evaluation(MODEL_NAME, call_gpt)
    compile_results(MODEL_NAME)