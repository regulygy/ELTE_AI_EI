
import os
import re
import yaml
import json
import argparse
from pathlib import Path
from tabulate import tabulate
from datetime import datetime
from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser

# In-process cache to ensure a single run file is chosen once per (task, model, results_dir) per process.
_RUN_FILE_CACHE = {}

REPO_ROOT = Path(__file__).resolve().parents[3]
EMOBENCH_ROOT = REPO_ROOT / "Main" / "EmoBench"

# Default base results directory (can be overridden by RESULTS_DIR env var)
DEFAULT_RESULTS_DIR = str(REPO_ROOT / "results")


def get_model_name(path):
    return path.split("/")[-1].replace(".", "_")


def load_yaml(file_path):
    data = {}
    with open(file_path, "r", encoding="utf-8") as stream:
        try:
            data = yaml.safe_load(stream)
        except yaml.YAMLError as e:
            print(e)
    return data


def parse_json_response(res):
    try:
        if res is None:
            raise ValueError("No response found")
        elif "```json" in res:
            regex = r"```json\s*([\s\S]*?)```"
            res = re.search(regex, res, re.DOTALL)
            res = res.group(0).replace("```json", "").replace("```", "")
        res = json.loads(res)
        return res
    except Exception as e:
        print(f"Error parsing JSON response: {e}")
        return

def get_response_format(task, lang, use_cot, use_ecot):
    #File path change
    res_config = load_yaml(str(EMOBENCH_ROOT / "src" / "configs" / "response.yaml"))
    res_format = """
{statement}
```json
    {{
    {conditions}
    }}
``` 
    """
        # Get statement based on mode
    if use_ecot and use_ecot != "None":
        if use_ecot not in res_config['ecot']:
            raise ValueError(f"Unknown ECOT variation: {use_ecot}")
        statement = res_config['ecot'][use_ecot][lang]
    elif use_cot:
        statement = res_config['cot'][lang]
    else:
        statement = res_config['base'][lang]
    
    # Get conditions
    conditions = res_config[task][lang]
    
    # Add reasoning if needed
    if use_ecot and use_ecot != "None":
        conditions = res_config['ecot_reasoning'][use_ecot][lang] + ",\n" + conditions
    elif use_cot:
        conditions = res_config['reasoning'][lang] + ",\n" + conditions
    
    return res_format.format(statement=statement, conditions=conditions)


def _ensure_results_dir(task, results_dir=None):
    """
    Ensure the results directory for the given task exists and return its path.
    results_dir can be an absolute path; if None the DEFAULT_RESULTS_DIR is used.
    """
    base = results_dir or DEFAULT_RESULTS_DIR
    file_dir = os.path.join(base, task)
    os.makedirs(file_dir, exist_ok=True)
    return file_dir


def get_next_run_file(task, model_name, use_cot, use_ecot, results_dir=None):
    """
    Pick and cache the next serial-numbered run filename for (task, model_name).
    Example names: modelname_version_001.jsonl, modelname_version_002.jsonl, ...
    Caches the selected filename for the lifetime of the process so repeated calls
    during a single run append to the same file. The cache key includes results_dir.
    """
    if use_ecot and use_ecot != "None":
            version = f"{use_ecot}_"
    elif use_cot:
            print('nameing with cot')
            version = f"cot_"
    else:
            
            version = "base"
    key = (task, model_name, version, results_dir or DEFAULT_RESULTS_DIR)
    if key in _RUN_FILE_CACHE:
        return _RUN_FILE_CACHE[key]

    file_dir = _ensure_results_dir(task, results_dir)

    # Find existing numbered runs
    nums = []
    pattern = re.compile(rf"^{re.escape(model_name)}_{re.escape(version)}(\d+)\.jsonl$")
    for fname in os.listdir(file_dir):
        m = pattern.match(fname)
        if m:
            nums.append(int(m.group(1)))
    next_serial = max(nums) + 1 if nums else 1
       
    filename = f"{model_name}_{version}{next_serial:03d}.jsonl"
    path = os.path.join(file_dir, filename)
    run_name = filename

    _RUN_FILE_CACHE[key] = path
    return path


def get_latest_run_file(task, model_name, use_cot, use_ecot, results_dir=None):
    """
    Return the path to the latest (highest-serial) run file for a model in a task folder,
    or None if none found. Old non-numbered files (model_name.jsonl) are considered
    older (treated as serial 0).
    """
    if use_ecot and use_ecot != "None":
            version = f"{use_ecot}_"
    elif use_cot:
            print('naming with cot config')
            version = f"cot_"
    else:
            version = "base"


    base = results_dir or DEFAULT_RESULTS_DIR
    file_dir = os.path.join(base, task)
    if not os.path.exists(file_dir):
        return None

    candidates = []
    numbered_pattern = re.compile(rf"^{re.escape(model_name)}_{re.escape(version)}(\d+)\.jsonl$")
    for fname in os.listdir(file_dir):
        m = numbered_pattern.match(fname)
        if m:
            candidates.append((int(m.group(1)), fname))
        elif fname == f"{model_name}.jsonl":
            candidates.append((0, fname))

    if not candidates:
        return None

    latest_fname = max(candidates, key=lambda x: x[0])[1]
    return os.path.join(file_dir, latest_fname)


def save_gen_results(data, task, model_name, use_cot, use_ecot, results_dir=None):
    """
    Append a single JSON object as a line to the run file selected by get_next_run_file.
    Ensures the results directory exists and uses utf-8 encoding.
    """
    file_name = get_next_run_file(task, model_name, use_cot, use_ecot, results_dir)

    with open(file_name, "a+", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
        f.write("\n")


def save_eval_results(results, use_cot, use_ecot, task, lang, model_name, run_name, eval_only = None, results_dir=None):
    """
    Save aggregated evaluation results into {results_dir}/{task}/leaderboard.json.
    Existing leaderboard entries for the model/lang are preserved/updated.
    """
    base = results_dir or DEFAULT_RESULTS_DIR
    file_dir = os.path.join(base, task)
    os.makedirs(file_dir, exist_ok=True)
    file_name = os.path.join(file_dir, "leaderboard.json")
   
    if not os.path.exists(file_name):
          with open(file_name, "w", encoding="utf-8") as f:
              json.dump({run_name: {lang: results}}, f, ensure_ascii=False, indent=2)
    else:
        with open(file_name, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        data[run_name] = data.get(run_name, {})
        data[run_name][lang] = results
        with open(file_name, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    print(
        "\n",
        tabulate(
            results.items(), headers=[f"{task} Category", "Accuracy"], tablefmt="grid"
        ),
        "\n",
    )
