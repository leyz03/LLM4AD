"""One short real request with a config's LLM settings, to see that the key, model and thinking switch work before a
run. BudgetedLLM keeps error text out of the traces, so a run itself only says 'api_error'; this prints the reason.

    python check_llm.py --config config_frontieror_pilot.json
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE))
os.environ['LLM4AD_MINIMAL_IMPORTS'] = '1'

from llm4ad.tools.llm.llm_api_https import HttpsApi, HttpsApiFatalError, HttpsApiRetryExhaustedError
from run_experiment import load_env


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--dotenv', type=Path, default=HERE.parents[2] / '.env')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    load_env(args.dotenv, config.get('provider'))
    endpoint, model = os.environ.get('LLM4AD_API_BASE_URL'), os.environ.get('LLM4AD_API_MODEL')
    print(f'{model} at {endpoint}, {json.dumps(config["llm"])}')
    llm = HttpsApi(host=endpoint, model=model, key=os.environ['LLM4AD_API_KEY'], max_retries=1, do_auto_trim=False,
                   **{**config['llm'], 'max_tokens': 512})
    started = time.monotonic()
    try:
        reply = llm.draw_sample('Write a Python function add(a, b) that returns the sum. Reply with one code block only.')
    except (HttpsApiFatalError, HttpsApiRetryExhaustedError) as error:
        print(f'FAILED: {error}' + (f' ({error.__cause__})' if error.__cause__ else ''))
        return 1
    usage = llm.last_usage
    reasoning = (usage.get('completion_tokens_details') or {}).get('reasoning_tokens') or 0
    print(f'{time.monotonic() - started:.1f} s, finish_reason {llm.last_finish_reason}, usage {json.dumps(usage)}\n{reply}')
    if reasoning and config['llm'].get('enable_thinking') is False:
        print(f'FAILED: enable_thinking is false, but the model used {reasoning} reasoning tokens')
        return 1
    if 'def add' not in reply:
        print('FAILED: no function in the reply')
        return 1
    print('OK')
    return 0


if __name__ == '__main__':
    sys.exit(main())
