import os
import json
import string
import re
from utils import load_yaml, save_eval_results, get_response_format
from pathlib import Path
from datetime import datetime
import pandas as pd
from typing import List, Dict, Any, Optional


def strip_markdown_fences(s: str) -> str:
    """
    Strip Markdown code fences from a string if present.
    Supports triple and quadruple backticks with optional language tags.
    
    Examples of supported formats:
    - ```json\n{...}\n```
    - ````\n{...}\n````
    - ```\n{...}\n```
    - ```json{"k":1}``` (no newline after language tag)
    - ```python_3\n{...}\n``` (underscores and digits in language tag)
    - Extra whitespace variants
    """
    s = s.strip()
    
    # Try quadruple backticks first (must be matched separately to ensure count matches)
    # Support underscores and digits in language tags, optional newline/whitespace after tag
    pattern_4 = r'^````[a-zA-Z0-9+\-_]*[ \t]*\n?(.*?)\n?````[ \t]*$'
    match = re.match(pattern_4, s, re.DOTALL)
    if match:
        return match.group(1).strip()
    
    # Try triple backticks
    # Support underscores and digits in language tags, optional newline/whitespace after tag
    pattern_3 = r'^```[a-zA-Z0-9+\-_]*[ \t]*\n?(.*?)\n?```[ \t]*$'
    match = re.match(pattern_3, s, re.DOTALL)
    if match:
        return match.group(1).strip()
    
    # Generic fallback: any fenced block starting and ending with backticks
    # Handles cases where language tags don't match standard patterns
    pattern_generic = r'^(`{3,})[^\n`]*\n?(.*?)\n?\1[ \t]*$'
    match = re.match(pattern_generic, s, re.DOTALL)
    if match:
        return match.group(2).strip()
    
    return s


def normalize_answer(value: Any) -> List[str]:
    """
    Normalize an answer value to a list of uppercase single letters (A-F).
    
    Accepts formats like:
    - "A" -> ["A"]
    - "C and D" -> ["C", "D"]
    - "A/B" -> ["A", "B"]
    - "A , B" -> ["A", "B"]
    - ["A", "B"] -> ["A", "B"]
    - '["A", "B"]' (JSON string) -> ["A", "B"]
    - "a" -> ["A"] (case-insensitive)
    
    Returns an empty list if the value is None, empty, or cannot be parsed.
    """
    if value is None:
        return []
    
    # If already a list, normalize each element
    if isinstance(value, list):
        result = []
        for item in value:
            if isinstance(item, str):
                letter = item.strip().upper()
                if len(letter) == 1 and letter.isalpha():
                    result.append(letter)
        return result
    
    if not isinstance(value, str):
        return []
    
    s = value.strip()
    if not s:
        return []
    
    # Try to parse as JSON array first
    if s.startswith('[') and s.endswith(']'):
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                result = []
                for item in parsed:
                    if isinstance(item, str):
                        letter = item.strip().upper()
                        if len(letter) == 1 and letter.isalpha():
                            result.append(letter)
                return result
        except json.JSONDecodeError:
            pass
    
    # If it's a single letter, return it
    if len(s) == 1 and s.isalpha():
        return [s.upper()]
    
    # Try splitting by common delimiters: " and ", "/", ",", "&", "or"
    # Order matters: try more specific patterns first
    delimiters = [
        r'\s+and\s+',  # " and "
        r'\s+or\s+',   # " or "
        r'\s*[/&]\s*', # "/" or "&"
        r'\s*,\s*',    # ","
    ]
    
    for delim in delimiters:
        parts = re.split(delim, s, flags=re.IGNORECASE)
        if len(parts) > 1:
            result = []
            for part in parts:
                letter = part.strip().upper()
                if len(letter) == 1 and letter.isalpha():
                    result.append(letter)
            if result:
                return result
    
    # Fallback: extract all single letters from the string
    # Note: Restricts to A-F range which covers typical multiple choice options
    letters = re.findall(r'\b([A-Fa-f])\b', s)
    if letters:
        return [l.upper() for l in letters]
    
    return []


def normalize_answer_str(value: Any) -> str:
    """
    Normalize an answer value and return as a semicolon-joined string.
    
    Returns empty string if normalization fails or returns empty list.
    """
    normalized = normalize_answer(value)
    return ";".join(normalized)


def extract_json_heuristic(s: str) -> Optional[Dict[str, Any]]:
    """
    Attempt to extract key-value pairs from a JSON-like string that may not be valid JSON.
    
    Uses regex to capture "key": value patterns and build a dict.
    Returns None if extraction fails.
    """
    s = s.strip()
    
    # Try to find JSON object boundaries
    start = s.find('{')
    end = s.rfind('}')
    
    if start == -1 or end == -1 or start >= end:
        return None
    
    json_str = s[start:end + 1]
    
    # Try standard JSON parse first
    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        pass
    
    # Heuristic extraction of key-value pairs
    # Pattern breakdown:
    #   "([^"]+)"       - Capture the key (quoted string without quotes inside)
    #   \s*:\s*         - Colon with optional whitespace
    #   (               - Start value capture group
    #     "(?:[^"\\]|\\.)*"  - String value (handles escaped chars)
    #     |[\d.]+           - Numeric value
    #     |null|true|false  - Boolean/null literals
    #     |\[[^\]]*\]       - Simple array (no nested arrays to avoid ReDoS)
    #   )               - End value capture group
    pattern = r'"([^"]+)"\s*:\s*("(?:[^"\\]|\\.)*"|[\d.]+|null|true|false|\[[^\]]*\])'
    
    result = {}
    for match in re.finditer(pattern, json_str, re.IGNORECASE):
        key = match.group(1)
        value_str = match.group(2)
        
        # Try to parse the value
        try:
            value = json.loads(value_str)
        except json.JSONDecodeError:
            # Keep as string if parsing fails
            value = value_str.strip('"')
        
        result[key] = value
    
    return result if result else None


def answers_match(label: str, answer_list: List[str], policy: str = "any") -> bool:
    """
    Check if the label matches the normalized answer list.
    
    Args:
        label: The expected single-letter label (e.g., "A", "B")
        answer_list: List of normalized answer letters
        policy: Match policy - "any" (default) means any element matches,
                "first" means only the first element must match
    
    Returns:
        True if there's a match according to the policy, False otherwise.
    """
    if not answer_list:
        return False
    
    label_upper = label.strip().upper() if isinstance(label, str) else ""
    
    if policy == "first":
        return answer_list[0] == label_upper
    else:  # "any" policy (default)
        return label_upper in answer_list


def is_answer_missing(answer: Any, answer_norm: str) -> bool:
    """
    Check if an answer is considered missing (None AND empty after normalization).
    
    An answer is considered missing only when:
    - The answer itself is None, AND
    - The normalized answer string is empty
    
    This allows for cases where the raw answer was successfully normalized even if
    the parsed answer is None.
    
    Args:
        answer: The parsed answer value (can be None)
        answer_norm: The normalized answer string
        
    Returns:
        True if the answer is missing, False otherwise.
    """
    return answer is None and (answer_norm == '' or answer_norm is None)


class Batch:
    GOOGLE_THINKING_BUDGETS = {
        "minimal": 128,
        "low": 256,
        "medium": 1024,
        "high": 2048,
    }
    GOOGLE_DEFAULT_THINKING_BUDGET = GOOGLE_THINKING_BUDGETS["medium"]
    GOOGLE_MAX_TOKENS_WITH_REASONING = 2048
    GOOGLE_MAX_TOKENS_BASE = 50
  
    def __init__(self, use_cot, use_ecot,
               model_type ="openai",
               model_path= "gpt-5-nano", 
               task="all", 
               lang="en", 
               data_path="data",  
               eval_only=False, reasoning= "medium", batch_path ="None" ):
  
        self.use_cot = use_cot
        self.use_ecot = use_ecot
        self.model_type = model_type
        self.model_path = model_path
        self.task = task 
        self.lang= lang
        self.eval_only = eval_only
        self.model_name = model_path
        
        self.data_path = f"/content/ELTE_ECOT/Main/EmoBench/{data_path}/{task}.jsonl"
        self.prompts = load_yaml("/content/ELTE_ECOT/Main/EmoBench/src/configs/prompts.yaml")
        self.responses = load_yaml("/content/ELTE_ECOT/Main/EmoBench/src/configs/response.yaml")
        self.ea_dir = "/content/ELTE_ECOT/results/EA"
        self.eu_dir  = "/content/ELTE_ECOT/results/EU"
        self.letters = string.ascii_uppercase
        self.reasoning = reasoning
        self.batch_path = batch_path

    def _to_openai_like(self, custom_id: Any, content_text: str, status_code: int = 200, error: Any = None) -> Dict[str, Any]:
        if not content_text:
            content_text = "{}"
        return {
            "custom_id": str(custom_id) if custom_id is not None else None,
            "response": {
                "status_code": status_code,
                "body": {
                    "choices": [
                        {
                            "message": {
                                "content": content_text
                            }
                        }
                    ]
                },
            },
            "error": error,
        }

    def _extract_gemini_content_text(self, obj: Dict[str, Any]) -> str:
        response = obj.get("response") or {}
        candidates = response.get("candidates") if isinstance(response, dict) else None
        content_text = ""
        if isinstance(candidates, list):
            for cand in candidates:
                content = (cand or {}).get("content") or {}
                parts = content.get("parts") or []
                if not isinstance(parts, list):
                    continue
                text_chunks = []
                for part in parts:
                    if isinstance(part, dict):
                        text = part.get("text")
                        if isinstance(text, str):
                            text_chunks.append(text)
                candidate_text = "".join(text_chunks).strip()
                if candidate_text:
                    content_text = candidate_text
                    break
        return content_text

    def _extract_anthropic_content_text(self, result: Any) -> str:
        if not isinstance(result, dict):
            return ""

        content = result.get("content")
        if content is None and isinstance(result.get("message"), dict):
            content = result["message"].get("content")

        if isinstance(content, str):
            return content.strip()

        text_chunks = []
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    text = part.get("text")
                    if isinstance(text, str):
                        text_chunks.append(text)
                    elif isinstance(part.get("content"), str):
                        text_chunks.append(part["content"])
        elif isinstance(content, dict):
            text = content.get("text")
            if isinstance(text, str):
                text_chunks.append(text)
        return "".join(text_chunks).strip()

    def normalize_batch_output(self, obj: Dict[str, Any]) -> Dict[str, Any]:
        """
        Normalize provider-specific batch output (OpenAI-like, Gemini-like, Anthropic-like)
        to the OpenAI-like schema used by parser/evaluator.
        """
        if not isinstance(obj, dict):
            return obj

        # OpenAI-like output already in expected schema
        response = obj.get("response")
        if (
            "custom_id" in obj
            and isinstance(response, dict)
            and isinstance(response.get("body"), dict)
            and isinstance(response["body"].get("choices"), list)
        ):
            return obj

        # Gemini-style output
        key = obj.get("key")
        is_gemini_output = (
            key is not None
            and isinstance(response, dict)
            and ("request" in obj or "candidates" in response)
        )
        if is_gemini_output:
            content_text = self._extract_gemini_content_text(obj)
            return self._to_openai_like(custom_id=key, content_text=content_text, status_code=200, error=None)

        # Anthropic-style output: result -> content -> text
        result = obj.get("result")
        if isinstance(result, dict):
            custom_id = obj.get("custom_id") or obj.get("customId") or obj.get("key")
            result_type = str(result.get("type") or "").lower()
            if result_type in {"errored", "error", "failed", "canceled", "cancelled"}:
                return self._to_openai_like(
                    custom_id=custom_id,
                    content_text="{}",
                    status_code=500,
                    error=result.get("error") or {"type": result.get("type")},
                )
            content_text = self._extract_anthropic_content_text(result)
            return self._to_openai_like(custom_id=custom_id, content_text=content_text, status_code=200, error=None)

        return obj

    def translate_gemini_output(self, obj: Dict[str, Any]) -> Dict[str, Any]:
        """Backward-compatible alias for provider-agnostic batch output normalization."""
        return self.normalize_batch_output(obj)

    def parse_batch_jsonl_to_df(self, path: str) -> pd.DataFrame:
        """
        Parse a JSONL file of batch responses where each line looks like the provided example.
        Extracts:
        - custom_id
        - inner JSON from assistant message content (reasoning, answer_q1, answer_q2, etc.)

        Returns a DataFrame with columns: custom_id, reasoning, answer_q1, answer_q2, ... (as available).
        Lines with non-200 status or invalid/missing content are skipped. 
        Malformed lines are skipped instead of raising exceptions.
        Rows with parse_error=True indicate fallback to raw content.
        """
        rows: List[Dict[str, Any]] = []
        if path.startswith("path="):
            path = path.split("=", 1)[1]
        if not os.path.exists(path):
            raise FileNotFoundError(f"Resolved path does not exist: {path}")
        with open(path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue

                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as e:
                    # Skip bad JSON lines
                    print(f"Skipping line {i}: invalid JSON - {e}")
                    continue

                obj = self.normalize_batch_output(obj)

                # Guard against missing custom_id; also support key/customId/nested request ids
                custom_id = obj.get("custom_id")
                if custom_id is None:
                    req_obj = obj.get("request")
                    req_obj = req_obj if isinstance(req_obj, dict) else {}
                    custom_id = (
                        obj.get("key")
                        or obj.get("customId")
                        or req_obj.get("custom_id")
                        or req_obj.get("customId")
                    )
                if custom_id is None:
                    print(f"Skipping line {i}: custom_id is None or not a string")
                    continue
                if not isinstance(custom_id, str):
                    custom_id = str(custom_id)
                custom_id = custom_id.strip()
                if not custom_id:
                    print(f"Skipping line {i}: custom_id is None or not a string")
                    continue
                    
                parts = custom_id.split("_", 1)  # limit to 2 parts just in case
                if len(parts) != 2 or not parts[0] or not parts[1]:
                    print(f"Skipping line {i}: custom_id is not in expected 'TASK_QID' format: {custom_id}")
                    continue
                task = parts[0]        # "EU"
                
                # Validate qid portion is an int; skip otherwise
                try:
                    qid = int(parts[1])
                except ValueError:
                    print(f"Skipping line {i}: qid portion '{parts[1]}' is not a valid integer")
                    continue
                
                resp: Dict[str, Any] = obj.get("response") or {}
                status = resp.get("status_code")
                error = obj.get("error")

                # Only keep successful responses
                if status != 200 or error not in (None, {}):
                    continue

                # Navigate to assistant content string
                try:
                    content_str = resp["body"]["choices"][0]["message"]["content"]
                except (KeyError, IndexError, TypeError) as e:
                    print(f"Skipping line {i}: missing content - {e}")
                    continue

                # The content is a JSON string; parse it
                inner: Optional[Dict[str, Any]] = None
                parse_error = False
                
                if isinstance(content_str, str):
                    s = content_str.strip()
                    
                    # Strip Markdown code fences if present (```json ... ``` or similar)
                    s = strip_markdown_fences(s)
                    
                    # Try stripping matching outer single or double quotes around the entire JSON blob
                    if len(s) >= 2 and ((s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'"))):
                        s = s[1:-1]
                    
                    try:
                        parsed = json.loads(s)
                        # Ensure result is a dict; if not, wrap it
                        if isinstance(parsed, dict):
                            inner = parsed
                        else:
                            inner = {"content": parsed}
                            parse_error = True
                    except json.JSONDecodeError:
                        # Try heuristic extraction of key-value pairs
                        heuristic_result = extract_json_heuristic(s)
                        if heuristic_result:
                            inner = heuristic_result
                            parse_error = True  # Mark as parse_error since we used heuristic
                        else:
                            # Fallback if it's not valid JSON (keep processed text)
                            inner = {"content": s}
                            parse_error = True
                elif isinstance(content_str, dict):
                    inner = content_str
                else:
                    inner = {"content": str(content_str)}
                    parse_error = True

                # Ensure answer fields exist (as None if missing) to avoid KeyError later
                # For EU: answer_q1, answer_q2; for EA: answer
                if "answer_q1" not in inner:
                    inner["answer_q1"] = None
                if "answer_q2" not in inner:
                    inner["answer_q2"] = None
                if "answer" not in inner:
                    inner["answer"] = None
                
                # Normalize answers and store both raw and normalized versions
                # For answer_q1
                if inner.get("answer_q1") is not None:
                    inner["answer_q1_raw"] = inner["answer_q1"]
                    inner["answer_q1_norm"] = normalize_answer_str(inner["answer_q1"])
                    normalized_list = normalize_answer(inner["answer_q1"])
                    # Store the first letter as the primary answer for simple comparisons
                    inner["answer_q1"] = normalized_list[0] if normalized_list else None
                else:
                    inner["answer_q1_raw"] = None
                    inner["answer_q1_norm"] = None
                
                # For answer_q2
                if inner.get("answer_q2") is not None:
                    inner["answer_q2_raw"] = inner["answer_q2"]
                    inner["answer_q2_norm"] = normalize_answer_str(inner["answer_q2"])
                    normalized_list = normalize_answer(inner["answer_q2"])
                    inner["answer_q2"] = normalized_list[0] if normalized_list else None
                else:
                    inner["answer_q2_raw"] = None
                    inner["answer_q2_norm"] = None
                
                # For answer (EA tasks)
                if inner.get("answer") is not None:
                    inner["answer_raw"] = inner["answer"]
                    inner["answer_norm"] = normalize_answer_str(inner["answer"])
                    normalized_list = normalize_answer(inner["answer"])
                    inner["answer"] = normalized_list[0] if normalized_list else None
                else:
                    inner["answer_raw"] = None
                    inner["answer_norm"] = None

                row = {"custom_id": custom_id, "qid": qid, "task": task, "parse_error": parse_error, **inner}
                rows.append(row)

        return pd.DataFrame(rows)

    def srank_choices(self, choices):
        output = []
        for i, c in enumerate(choices):
            output.append(f"{self.letters[i]}) {c}")
        return "; ".join(output)
        
    def batch_naming(self) -> str:
        #create a new 
        timestamp = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
        if self._is_ecot_enabled():
            version = f"{self.use_ecot}"
        elif self.use_cot == True:
            version = f"cot"
        else:
            version = "base"
        model= self.model_path.replace('-', '_')
        batch_name = f"{model}_{self.lang}_{version}_{timestamp}.jsonl"
        batches_dir = "/content/ELTE_ECOT/batches/"
        batch_dir = os.path.join(batches_dir, batch_name)
        #create the yaml file
        os.makedirs(batches_dir, exist_ok=True)
        open(batch_dir, "a").close()
        print(f"JSONL file ready at: {batch_dir}")

        return batch_dir
    

    def _is_ecot_enabled(self) -> bool:
        """Check if ecot is enabled (not None and not the string "None")."""
        return self.use_ecot is not None and self.use_ecot != "None"

    def _google_thinking_budget(self) -> int:
        if not (self._is_ecot_enabled() or self.use_cot):
            return 0
        return self.GOOGLE_THINKING_BUDGETS.get(self.reasoning, self.GOOGLE_DEFAULT_THINKING_BUDGET)

    def _should_use_google_batch_format(self) -> bool:
        model = str(self.model_path or "").strip().lower()
        if not model:
            return False
        return (
            model.startswith("gemini")
            or model.startswith("models/gemini")
            or model.startswith("google/gemini")
        )
  
    def write_batch(self) -> None:
        if self._should_use_google_batch_format():
            self.write_batch_Google()
            return

        batch_dir = self.batch_naming() 
        
        # Load data files once outside the loops for performance
        df_eu = pd.read_json("/content/ELTE_ECOT/Main/EmoBench/data/EU.jsonl", lines=True)
        mi_eu = df_eu.set_index(["qid", "language"])
        df_ea = pd.read_json("/content/ELTE_ECOT/Main/EmoBench/data/EA.jsonl", lines=True)
        mi_ea = df_ea.set_index(["qid", "language"])
        
        # include : "temperature" = 0.6, "top_p" = 0.9 if not default
        with open(batch_dir, "a", encoding="utf-8") as f:
            for i in range (1, 201): #first EU tasks (EA later)
                qid=i

                scenario = mi_eu.at[(i, self.lang), "scenario"]
                subject  = mi_eu.at[(i, self.lang), "subject"]
                emotion_choices  = mi_eu.at[(i, self.lang), "emotion_choices"]
                cause_choices = mi_eu.at[(i, self.lang), "cause_choices"]   
                c_choices = self.srank_choices(cause_choices)         
                emo_choices = self.srank_choices(emotion_choices)
                reasoning = self.reasoning
                

                

                if self._is_ecot_enabled():
                    reson = self.responses["reasoning"][self.lang]
                    subver = self.use_ecot
                    ver = "ecot"
                    tokens = 2048
                elif self.use_cot :
                    reson = self.responses["reasoning"][self.lang]
                    ver = "cot"
                    subver = None
                    tokens = 2048
                else:
                    reson = ""
                    ver = "base"
                    subver = None
                    tokens = 50
                
                qformat= get_response_format(task = 'EU', lang = self.lang, use_cot= self.use_cot, use_ecot=self.use_ecot)

                if subver != None :
                    COT = self.responses[ver][subver][self.lang]
                elif subver == None :
                    COT = self.responses[ver][self.lang]

                sys_prompt =  self.prompts["sys"][self.lang]

                task_prompt = f"{scenario}, ## Question 1: What emotion(s) would {subject} ultimately feel in this situation?  ## Choices for Question 1: {emo_choices} ## Question 2: Why would {subject} feel that way? ## Choices for Question 2: {c_choices} ## {qformat}"

                payload = {
                    "custom_id": f"EU_{qid}",
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": {
                        "model": self.model_path,
                        "reasoning_effort": reasoning,
                        "max_completion_tokens": tokens,           # keep as int if it's numeric
                        "messages": [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": task_prompt},
                        ],
                    },
                }

                f.write(json.dumps(payload, ensure_ascii=False))
                f.write("\n")

            
            for i in range (1, 201): #now EA tasks 
                qid=i
                scenario = mi_ea.at[(i, self.lang), "scenario"]
                subject  = mi_ea.at[(i, self.lang), "subject"]
                ch  = mi_ea.at[(i, self.lang), "choices"]
                q_type   = mi_ea.at[(i, self.lang), "question type"]
                choices = self.srank_choices(ch)
                reasoning = self.reasoning
                

                

                if self._is_ecot_enabled():
                    reson = self.responses["reasoning"][self.lang]
                    subver = self.use_ecot
                    ver = "ecot"
                    tokens = 2048
                elif self.use_cot :
                    reson = self.responses["reasoning"][self.lang]
                    ver = "cot"
                    subver = None
                    tokens = 2048
                else:
                    reson = ""
                    ver = "base"
                    subver = None
                    tokens = 50
                
                qformat= get_response_format(task = 'EA', lang = self.lang, use_cot= self.use_cot, use_ecot=self.use_ecot)
                if subver != None :
                    COT = self.responses[ver][subver][self.lang]
                elif subver == None :
                    COT = self.responses[ver][self.lang]

                sys_prompt =  self.prompts["sys"][self.lang]

                task_prompt = f"## Scenario {scenario} ## Question: In this scenario, what is the most effective {q_type} for {subject}? ## Choices: {choices} ;{qformat}"
                
                
                payload = {
                    "custom_id": f"EA_{qid}",
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": {
                        "model": self.model_path,
                        "reasoning_effort": reasoning,
                        "max_completion_tokens": tokens,           # keep as int if it's numeric
                        "messages": [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": task_prompt},
                        ],
                    },
                }

                f.write(json.dumps(payload, ensure_ascii=False))
                f.write("\n")

        print("batch finished, please check before uploading, check check")
    
    def batch_eval(self)->None:
        batch_path = self.batch_path
        batch_name = os.path.basename(batch_path)
        
        df_EU = pd.read_json("/content/ELTE_ECOT/Main/EmoBench/data/EU.jsonl", lines= True)
        df_EA = pd.read_json("/content/ELTE_ECOT/Main/EmoBench/data/EA.jsonl", lines= True)
        df_batch = self.parse_batch_jsonl_to_df(batch_path)

        # If no valid responses were parsed, print message and return
        if df_batch.empty:
            print("No responses to evaluate")
            return
       
        ea_path = "/content/ELTE_ECOT/results/EA" 
        eu_path ="/content/ELTE_ECOT/results/EU"
        new_ea = os.path.join(ea_path, batch_name )
        new_eu = os.path.join(eu_path, batch_name )

        open(new_eu, "a").close() #create file for EU responses
        open(new_ea, "a").close() #create file for EA responses



        cid_list = df_batch['custom_id'].tolist()
        df_idx = df_batch.set_index('custom_id')
        df_idu = df_EU.set_index(['qid','language'])
        df_ida = df_EA.set_index(['qid','language'])
        #itarete through all responses, identifing by qid and task, to compare answers with labels in original tasks
        for i in cid_list: 
            language = self.lang
            #from batch file
            task = df_idx.at[i, 'task']
            qid = df_idx.at[i, 'qid']
            # Use .get-style access via pandas to avoid KeyError; None if missing
            row_data = df_idx.loc[i]
            e_answ = row_data.get('answer_q1')
            c_answ = row_data.get('answer_q2')
            answ = row_data.get('answer')
            
            # Get raw and normalized versions
            e_answ_raw = row_data.get('answer_q1_raw')
            c_answ_raw = row_data.get('answer_q2_raw')
            answ_raw = row_data.get('answer_raw')
            e_answ_norm = row_data.get('answer_q1_norm', '')
            c_answ_norm = row_data.get('answer_q2_norm', '')
            answ_norm = row_data.get('answer_norm', '')


            if task == 'EU':
                 #from task files
                c_cat = df_idu.loc[(qid, language), 'coarse_category']
                f_cat = df_idu.loc[(qid, language), 'finegrained_category']

                emo_choices = df_idu.loc[(qid, language), 'emotion_choices']
                cause_choices =  df_idu.loc[(qid, language), 'cause_choices']         
                e_l = df_idu.loc[(qid, language), 'emotion_label']
                c_l =  df_idu.loc[(qid, language), 'cause_label']

                emo_label=  self.letters[emo_choices.index(e_l)]
                cause_label= self.letters[cause_choices.index(c_l)]

                

                with open(new_eu, "a", encoding="utf-8") as f:
                    payload = {
                        "qid": f"{qid}",
                        "lang": f"{language}",
                        "coarse_category": f"{c_cat}",
                        "finegrained_category": f"{f_cat}",
                        "emo_label": f"{emo_label}",
                        "emo_answer": e_answ,
                        "emo_answer_raw": e_answ_raw,
                        "emo_answer_norm": e_answ_norm,
                        "cause_label": f"{cause_label}",
                        "cause_answer": c_answ,
                        "cause_answer_raw": c_answ_raw,
                        "cause_answer_norm": c_answ_norm
                    }
                    f.write(json.dumps(payload, ensure_ascii=False))
                    f.write("\n")

            elif task == 'EA':
                #from task files
                category = df_ida.loc[(qid,language),'category']
                choices = df_ida.loc[(qid, language), 'choices']
                l = df_ida.loc[(qid, language), 'label']
                label=  self.letters[choices.index(l)]
                
                

                with open(new_ea, "a", encoding="utf-8") as f:
                    payload = {
                        "qid": f"{qid}",
                        "lang": f"{language}",
                        "category": f"{category}",
                        "label": f"{label}",
                        "answer": answ,
                        "answer_raw": answ_raw,
                        "answer_norm": answ_norm
                    }
                    f.write(json.dumps(payload, ensure_ascii=False))
                    f.write("\n")

            else :
                raise ValueError(f" 'task' is not found")

        self.evaluate_batch_results(new_eu)
        self.evaluate_batch_results(new_ea)

        return

    def evaluate_batch_results(self, path):
        print(
            f"> Evaluating {self.task}-{self.lang} results for {path}..."
        )

        # Handle empty file or file that doesn't exist
        try:
            responses = pd.read_json(
                    path_or_buf=path, lines=True, encoding="utf-8"
                )
        except ValueError:
            # Empty file or invalid JSON
            print(f"No responses to evaluate in {path}")
            return
        
        if responses.empty:
            print(f"No responses to evaluate in {path}")
            return
            
        responses = responses[responses["lang"] == self.lang]
        
        # Check if responses is empty after filtering
        if responses.empty:
            print(f"No responses to evaluate for language {self.lang}")
            return
            
        task = self.is_in_folder(path)
        
        # Initialize results dict
        results = {}
        
        if task == 'EA':
            # Include all rows with a valid label - missing answers count as incorrect
            valid_responses = responses[responses["label"].notna()].copy()
            
            if valid_responses.empty:
                print(f"No valid EA responses to evaluate (missing labels)")
                return
            
            # Use any-match policy: label matches if it's in the normalized answer list
            # Missing/null answers return False (incorrect)
            def ea_accuracy(row):
                label = row.get("label", "")
                answer_norm = row.get("answer_norm")
                answer = row.get("answer")
                
                # Try normalized answer first
                if pd.notna(answer_norm) and str(answer_norm).strip() != '':
                    answer_list = normalize_answer(answer_norm)
                    if answers_match(label, answer_list, policy="any"):
                        return True
                
                # Fall back to direct answer comparison
                if pd.notna(answer):
                    answer_list = normalize_answer(answer)
                    if answers_match(label, answer_list, policy="any"):
                        return True
                    # Direct string comparison for backwards compatibility
                    if str(answer).strip().upper() == str(label).strip().upper():
                        return True
                
                # Missing or unmatched answer counts as incorrect
                return False
            
            valid_responses["accuracy"] = valid_responses.apply(ea_accuracy, axis=1)
            
            # Report how many responses had missing answers
            if 'answer_norm' in valid_responses.columns:
                missing_count = ((valid_responses["answer"].isna()) & 
                                 (valid_responses["answer_norm"].isna() | (valid_responses["answer_norm"].astype(str).str.strip() == ''))).sum()
            else:
                missing_count = valid_responses["answer"].isna().sum()
            if missing_count > 0:
                print(f"Note: {missing_count} EA responses had missing answers (counted as incorrect)")
            
            category_results = valid_responses.groupby("category")["accuracy"].mean().reset_index()
            results = category_results.set_index("category").to_dict()["accuracy"]
            results["Overall"] = valid_responses["accuracy"].mean()
        elif task == 'EU':
            # Include all rows with valid labels - missing answers count as incorrect
            valid_responses = responses[
                (responses["emo_label"].notna()) & 
                (responses["cause_label"].notna())
            ].copy()
            
            if valid_responses.empty:
                print(f"No valid EU responses to evaluate (missing labels)")
                return
            
            # Use any-match policy for both emo and cause
            # Missing/null answers return False (incorrect)
            def eu_accuracy(row):
                emo_label = row.get("emo_label", "")
                cause_label = row.get("cause_label", "")
                emo_answer_norm = row.get("emo_answer_norm")
                cause_answer_norm = row.get("cause_answer_norm")
                emo_answer = row.get("emo_answer")
                cause_answer = row.get("cause_answer")
                
                # Check emotion match
                emo_match = False
                if pd.notna(emo_answer_norm) and str(emo_answer_norm).strip() != '':
                    emo_list = normalize_answer(emo_answer_norm)
                    emo_match = answers_match(emo_label, emo_list, policy="any")
                if not emo_match and pd.notna(emo_answer):
                    emo_list = normalize_answer(emo_answer)
                    emo_match = answers_match(emo_label, emo_list, policy="any")
                    if not emo_match:
                        # Direct comparison for backwards compatibility
                        emo_match = str(emo_answer).strip().upper() == str(emo_label).strip().upper()
                
                # Check cause match
                cause_match = False
                if pd.notna(cause_answer_norm) and str(cause_answer_norm).strip() != '':
                    cause_list = normalize_answer(cause_answer_norm)
                    cause_match = answers_match(cause_label, cause_list, policy="any")
                if not cause_match and pd.notna(cause_answer):
                    cause_list = normalize_answer(cause_answer)
                    cause_match = answers_match(cause_label, cause_list, policy="any")
                    if not cause_match:
                        # Direct comparison for backwards compatibility
                        cause_match = str(cause_answer).strip().upper() == str(cause_label).strip().upper()
                
                return emo_match and cause_match
            
            valid_responses["accuracy"] = valid_responses.apply(eu_accuracy, axis=1)
            
            # Report how many responses had missing answers
            if 'emo_answer_norm' in valid_responses.columns:
                missing_emo = ((valid_responses["emo_answer"].isna()) & 
                               (valid_responses["emo_answer_norm"].isna() | (valid_responses["emo_answer_norm"].astype(str).str.strip() == ''))).sum()
                missing_cause = ((valid_responses["cause_answer"].isna()) & 
                                 (valid_responses["cause_answer_norm"].isna() | (valid_responses["cause_answer_norm"].astype(str).str.strip() == ''))).sum()
            else:
                missing_emo = valid_responses["emo_answer"].isna().sum()
                missing_cause = valid_responses["cause_answer"].isna().sum()
            if missing_emo > 0 or missing_cause > 0:
                print(f"Note: {missing_emo} EU responses had missing emotion answers, {missing_cause} had missing cause answers (counted as incorrect)")
            
            category_results = valid_responses.groupby("coarse_category")["accuracy"].mean().reset_index()
            results = category_results.set_index("coarse_category").to_dict()["accuracy"]
            results["Overall"] = valid_responses["accuracy"].mean()
        else:
            print(f"Unknown task type for path: {path}")
            return
        
        print(responses.columns.tolist())

        save_eval_results(results=results, use_cot=self.use_cot, use_ecot=self.use_ecot,task = task, lang=self.lang, model_name=self.model_name, run_name = path, eval_only = self.eval_only)

        
    def is_in_folder(self, path):
        #checks where the batch results are, and assigns task type
        p = Path(path).resolve()
        ea = Path(self.ea_dir).resolve()
        eu = Path(self.eu_dir).resolve()

        try:
            p.relative_to(ea)
            return 'EA'
        except ValueError:
            print('not EA')
            pass

        try:
            p.relative_to(eu)
            return 'EU'
        except ValueError:
            print('not EU')
            pass

        return None  

    def write_batch_Google(self) -> None:
        if not str(self.model_path or "").strip():
            raise ValueError("model_path must be provided and non-empty for Google batch generation")

        batch_dir = self.batch_naming()

        df_eu = pd.read_json("/content/ELTE_ECOT/Main/EmoBench/data/EU.jsonl", lines=True)
        mi_eu = df_eu.set_index(["qid", "language"])
        df_ea = pd.read_json("/content/ELTE_ECOT/Main/EmoBench/data/EA.jsonl", lines=True)
        mi_ea = df_ea.set_index(["qid", "language"])

        if self._is_ecot_enabled() or self.use_cot:
            tokens = self.GOOGLE_MAX_TOKENS_WITH_REASONING
        else:
            tokens = self.GOOGLE_MAX_TOKENS_BASE
        thinking_budget = self._google_thinking_budget()

        sys_prompt = self.prompts["sys"][self.lang]

        with open(batch_dir, "a", encoding="utf-8") as f:
            for i in range(1, 201):
                qid = i
                scenario = mi_eu.at[(i, self.lang), "scenario"]
                subject = mi_eu.at[(i, self.lang), "subject"]
                emotion_choices = mi_eu.at[(i, self.lang), "emotion_choices"]
                cause_choices = mi_eu.at[(i, self.lang), "cause_choices"]
                c_choices = self.srank_choices(cause_choices)
                emo_choices = self.srank_choices(emotion_choices)
                qformat = get_response_format(task='EU', lang=self.lang, use_cot=self.use_cot, use_ecot=self.use_ecot)
                task_prompt = f"{scenario}, ## Question 1: What emotion(s) would {subject} ultimately feel in this situation?  ## Choices for Question 1: {emo_choices} ## Question 2: Why would {subject} feel that way? ## Choices for Question 2: {c_choices} ## {qformat}"
                
               

                payload = {
                    "key": f"EU_{qid}",
                    "request": {
                        "model": self.model_path,
                        "systemInstruction":  {"parts":
                            [{"text": sys_prompt}]},
                        "contents": [{
                            "role": "user", "parts":[{"text": task_prompt}]
                        }],
                        "generationConfig": {"temperature": 1,  "maxOutputTokens": tokens, "thinkingConfig": {"thinkingBudget": 0}}}
                        }

                f.write(json.dumps(payload, ensure_ascii=False))
                f.write("\n")

            for i in range(1, 201):
                qid = i
                scenario = mi_ea.at[(i, self.lang), "scenario"]
                subject = mi_ea.at[(i, self.lang), "subject"]
                ch = mi_ea.at[(i, self.lang), "choices"]
                q_type = mi_ea.at[(i, self.lang), "question type"]
                choices = self.srank_choices(ch)
                qformat = get_response_format(task='EA', lang=self.lang, use_cot=self.use_cot, use_ecot=self.use_ecot)
                task_prompt = f"## Scenario {scenario} ## Question: In this scenario, what is the most effective {q_type} for {subject}? ## Choices: {choices} ;{qformat}"
                
                
                payload = {
                    "key": f"EA_{qid}",
                    "request": {
                        "model": self.model_path,
                        "systemInstruction":  {"parts":
                            [{"text": sys_prompt}]},
                        "contents": [{
                            "role": "user", "parts":[{"text": task_prompt}]
                        }],
                        "generationConfig": {"temperature": 1,  "maxOutputTokens": tokens, "thinkingConfig": {"thinkingBudget": 0}}}
                        }

                f.write(json.dumps(payload, ensure_ascii=False))
                f.write("\n")

        print("batch finished, please check before uploading, check check")

    def write_batch_Anthropic(self) -> None:
        if self._should_use_google_batch_format():
            self.write_batch_Google()
            return

        batch_dir = self.batch_naming() 
        
        # Load data files once outside the loops for performance
        df_eu = pd.read_json("/content/ELTE_ECOT/Main/EmoBench/data/EU.jsonl", lines=True)
        mi_eu = df_eu.set_index(["qid", "language"])
        df_ea = pd.read_json("/content/ELTE_ECOT/Main/EmoBench/data/EA.jsonl", lines=True)
        mi_ea = df_ea.set_index(["qid", "language"])
        
        # include : "temperature" = 0.6, "top_p" = 0.9 if not default
        with open(batch_dir, "a", encoding="utf-8") as f:
            for i in range (1, 201): #first EU tasks (EA later)
                qid=i

                scenario = mi_eu.at[(i, self.lang), "scenario"]
                subject  = mi_eu.at[(i, self.lang), "subject"]
                emotion_choices  = mi_eu.at[(i, self.lang), "emotion_choices"]
                cause_choices = mi_eu.at[(i, self.lang), "cause_choices"]   
                c_choices = self.srank_choices(cause_choices)         
                emo_choices = self.srank_choices(emotion_choices)
                reasoning = self.reasoning
                

                

                if self._is_ecot_enabled():
                    reson = self.responses["reasoning"][self.lang]
                    subver = self.use_ecot
                    ver = "ecot"
                    tokens = 2048
                elif self.use_cot :
                    reson = self.responses["reasoning"][self.lang]
                    ver = "cot"
                    subver = None
                    tokens = 2048
                else:
                    reson = ""
                    ver = "base"
                    subver = None
                    tokens = 50
                
                qformat= get_response_format(task = 'EU', lang = self.lang, use_cot= self.use_cot, use_ecot=self.use_ecot)

                if subver != None :
                    COT = self.responses[ver][subver][self.lang]
                elif subver == None :
                    COT = self.responses[ver][self.lang]

                sys_prompt =  self.prompts["sys"][self.lang]

                task_prompt = f"{scenario}, ## Question 1: What emotion(s) would {subject} ultimately feel in this situation?  ## Choices for Question 1: {emo_choices} ## Question 2: Why would {subject} feel that way? ## Choices for Question 2: {c_choices} ## {qformat}"
      #line = {"custom_id":"request-1",
      #"params":{"model":"claude-opus-4-8",
                    #"max_tokens":1024,
                    #"messages":[{"role":"user","content":"Your prompt here"}],ű
                    #"system":"",
                    #"temperature":1.0,"top_p":1.0,"top_k":0,"metadata":{},"stop_sequences":[],"stream":false,"tools":[]}}

                payload = {
                    "custom_id": f"EU_{qid}",
                    "params":{
                        "model": self.model_path,
                        "max_tokens": tokens,
                        "thinking":{"type": "disabled"},

                        "messages": [
                            {"role": "user", "content": task_prompt}],
                        "system":f"{sys_prompt}",
                        "temperature": 1.0
                        
                    },
                }

                f.write(json.dumps(payload, ensure_ascii=False))
                f.write("\n")

            
            for i in range (1, 201): #now EA tasks 
                qid=i
                scenario = mi_ea.at[(i, self.lang), "scenario"]
                subject  = mi_ea.at[(i, self.lang), "subject"]
                ch  = mi_ea.at[(i, self.lang), "choices"]
                q_type   = mi_ea.at[(i, self.lang), "question type"]
                choices = self.srank_choices(ch)
                reasoning = self.reasoning
                

                

                if self._is_ecot_enabled():
                    reson = self.responses["reasoning"][self.lang]
                    subver = self.use_ecot
                    ver = "ecot"
                    tokens = 2048
                elif self.use_cot :
                    reson = self.responses["reasoning"][self.lang]
                    ver = "cot"
                    subver = None
                    tokens = 2048
                else:
                    reson = ""
                    ver = "base"
                    subver = None
                    tokens = 50
                
                qformat= get_response_format(task = 'EA', lang = self.lang, use_cot= self.use_cot, use_ecot=self.use_ecot)
                if subver != None :
                    COT = self.responses[ver][subver][self.lang]
                elif subver == None :
                    COT = self.responses[ver][self.lang]

                sys_prompt =  self.prompts["sys"][self.lang]

                task_prompt = f"## Scenario {scenario} ## Question: In this scenario, what is the most effective {q_type} for {subject}? ## Choices: {choices} ;{qformat}"
                
                
                payload = {
                    "custom_id": f"EA_{qid}",
                    "params":{
                        "model": self.model_path,
                        "max_tokens": tokens,
                        "thinking":{"type": "disabled"},
                        "messages": [
                            {"role": "user", "content": task_prompt}],
                        "system":f"{sys_prompt}",
                        "temperature": 1.0
                        
                    },
                }

                f.write(json.dumps(payload, ensure_ascii=False))
                f.write("\n")

        print("batch finished, please check before uploading, check check")
