import os
from dotenv import load_dotenv
import time
import openai
import anthropic
from mini_shared_logic import run_model_evaluation, compile_results

# setup
load_dotenv()
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "your-anthropic-key")
client = anthropic.Anthropic(
    api_key=ANTHROPIC_API_KEY,
    base_url="https://api.anthropic.com"
)
MODEL_NAME = "claude-sonnet-4-6"

def call_claude(system_prompt, user_prompt, max_retries=3):
    TIMEOUT_SECONDS = 60.0
    base_delay = 5.0

    for attempt in range(max_retries):
        try:
            response = client.messages.create(
                model=MODEL_NAME,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
                max_tokens=4096,
                temperature=0.2,
                timeout=TIMEOUT_SECONDS
            )
            return response.content[0].text

        except (anthropic.RateLimitError, anthropic.APITimeoutError, anthropic.APIConnectionError) as e:
            wait_time = base_delay * (2 ** attempt)
            print(f"\n[!] Network issue for {MODEL_NAME}. Retrying...")
            time.sleep(wait_time)
        except Exception as e:
            print(f"\n[!] Error calling {MODEL_NAME}: {e}")
            return None

    print(f"\n[!] Max retries reached for {MODEL_NAME}. Skipping prompt.")
    return None

if __name__ == "__main__":
    run_model_evaluation(MODEL_NAME, call_claude)
    compile_results(MODEL_NAME)