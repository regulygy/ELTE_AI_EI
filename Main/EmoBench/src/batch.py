import os
import yaml
import json
import string
import re
from utils import load_yaml, save_eval_results, get_response_format
from pathlib import Path
from datetime import datetime
import pandas as pd
from data import DataLoader
from typing import List, Dict, Any, Optional


def strip_markdown_fences(s: str) -> str:
    """
    Strip Markdown code fences from a string if present.
    Supports triple and quadruple backticks with optional language tags.
    
    Examples of supported formats:
    - ```json\n{...}\n```
    - ````\n{...}\n````
    - ```\n{...}\n```
    """
    # Try quadruple backticks first (must be matched separately to ensure count matches)
    pattern_4 = r'^````[a-zA-Z0-9+\-]*\s*\n?(.*?)\n?````\s*$'
    match = re.match(pattern_4, s, re.DOTALL)
    if match:
        return match.group(1).strip()
    
    # Try triple backticks
    pattern_3 = r'^```[a-zA-Z0-9+\-]*\s*\n?(.*?)\n?```\s*$'
    match = re.match(pattern_3, s, re.DOTALL)
    if match:
        return match.group(1).strip()
    
    return s


class Batch:
  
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

    def parse_batch_jsonl_to_df(self, path: str) -> pd.DataFrame:
        """
        Parse a JSONL file of batch responses where each line looks like the provided example.
        Extracts:
        - custom_id
        - inner JSON from assistant message content (reasoning, answer_q1, answer_q2, etc.)

        Returns a DataFrame with columns: custom_id, reasoning, answer_q1, answer_q2, ... (as available).
        Lines with non-200 status or invalid/missing content are skipped. 
        Part AI i am not a programmer, if you read this I am so sorry...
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

                custom_id = obj.get("custom_id")
                parts = custom_id.split("_", 1)  # limit to 2 parts just in case
                if len(parts) != 2 or not parts[0] or not parts[1]:
                    raise ValueError(f"custom_id is not in expected 'TASK_QID' format: {custom_id}")
                task = parts[0]        # "EU"
                qid = int(parts[1])         # "1"
                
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
                if isinstance(content_str, str):
                    s = content_str.strip()
                    
                    # Strip Markdown code fences if present (```json ... ``` or similar)
                    s = strip_markdown_fences(s)
                    
                    try:
                        inner = json.loads(s)
                    except json.JSONDecodeError:
                        # Try stripping accidental outer quotes that wrap a JSON object/array
                        # e.g., '"{\"key\": \"value\"}"' -> '{"key": "value"}'
                        stripped = s
                        if len(s) >= 2 and ((s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'"))):
                            stripped = s[1:-1]
                        try:
                            inner = json.loads(stripped)
                        except json.JSONDecodeError:
                            # Fallback if it's not valid JSON (keep raw text)
                            inner = {"content": s}
                elif isinstance(content_str, dict):
                    inner = content_str
                else:
                    inner = {"content": str(content_str)}

                row = {"custom_id" : custom_id,"qid": qid, "task" : task, **inner}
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
        if self.use_ecot != "None":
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
    

  
    def write_batch(self) -> None:

        batch_dir = self.batch_naming() 
        # include : "temperature" = 0.6, "top_p" = 0.9 if not default
        with open(batch_dir, "a", encoding="utf-8") as f:
            for i in range (1, 201): #first EU tasks (EA later)
                qid=i

                df = pd.read_json("/content/ELTE_ECOT/Main/EmoBench/data/EU.jsonl", lines= True)
                mi = df.set_index(["qid", "language"])
                scenario = mi.at[(i, self.lang), "scenario"]
                subject  = mi.at[(i, self.lang), "subject"]
                emotion_choices  = mi.at[(i, self.lang), "emotion_choices"]
                cause_choices = mi.at[(i, self.lang), "cause_choices"]   
                c_choices = self.srank_choices(cause_choices)         
                emo_choices = self.srank_choices(emotion_choices)
                reasoning = self.reasoning
                

                

                if self.use_ecot != "None":
                    reson = self.responses["reasoning"][self.lang]
                    subver = self.use_ecot
                    ver = "ecot"
                    tokens = 2048
                elif self.use_cot :
                    reson = self.responses["reasoning"][self.lang]
                    ver = "cot"
                    subver = None
                    tokens = 2048
                elif self.use_ecot == "None" and self.use_cot == False :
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

                task_prompt = f"{scenario}, ## Question 1: What emotion(s) would {subject} ultimately feel in this situation?  ## Choices for Question 1: {emo_choices} ## Question 2: Why would {subject} feel these emotions in this situation? ## Choices for Question 2: {c_choices}; {COT};  {reson};  {qformat} "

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
                df = pd.read_json("/content/ELTE_ECOT/Main/EmoBench/data/EA.jsonl", lines= True)
                mi = df.set_index(["qid", "language"])
                scenario = mi.at[(i, self.lang), "scenario"]
                subject  = mi.at[(i, self.lang), "subject"]
                ch  = mi.at[(i, self.lang), "choices"]
                q_type   = mi.at[(i, self.lang), "question type"]
                choices = self.srank_choices(ch)
                reasoning = self.reasoning
                

                

                if self.use_ecot != "None":
                    reson = self.responses["reasoning"][self.lang]
                    subver = self.use_ecot
                    ver = "ecot"
                    tokens = 2048
                elif self.use_cot :
                    reson = self.responses["reasoning"][self.lang]
                    ver = "cot"
                    subver = None
                    tokens = 2048
                elif self.use_ecot == "None" and self.use_cot == False :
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

                task_prompt = f"## Scenario {scenario} ## Question: In this scenario, what is the most effective {q_type} for {subject}? ## Choices: {choices} ;{COT}; {reson}; {qformat}"
                
                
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
            e_answ = df_idx.at[i, 'answer_q1']
            c_answ = df_idx.at[i, 'answer_q2']
            answ = df_idx.at[i, 'answer']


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
                        "emo_answer": f"{e_answ}",
                        "cause_label": f"{cause_label}",
                        "cause_answer": f"{c_answ}"                    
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
                        "answer": f"{answ}"
                    }
                    f.write(json.dumps(payload, ensure_ascii=False))
                    f.write("\n")

            else :
                raise ValueError(f" 'task' is not found")

        self.evaluate_batch_results(new_eu)
        self.evaluate_batch_results(new_ea)

        return

        
        


            
            
            #???? needed? parse_json_response(res) #returns res if there is a json response





        return None

    def evaluate_batch_results(self, path):
        print(
            f"> Evaluating {self.task}-{self.lang} results for {path}..."
        )

        responses = pd.read_json(
                path_or_buf=path, lines=True, encoding="utf-8"
            )
        responses = responses[responses["lang"] == self.lang]
        task = self.is_in_folder(path)
        
        if responses is not None and len(responses):
            if task == 'EA':
                responses["accuracy"] = responses["label"] == responses["answer"]
                results = responses.groupby("category")["accuracy"].mean().reset_index()
                results = results.set_index("category").to_dict()["accuracy"]
            elif task == 'EU':
                responses["accuracy"] = (
                    responses["emo_label"] == responses["emo_answer"]
                ) & (responses["cause_label"] == responses["cause_answer"])
                results = responses.groupby("coarse_category")["accuracy"].mean().reset_index()
                
                results = results.set_index("coarse_category").to_dict()["accuracy"]
        
        print(responses.columns.tolist())
                
        results["Overall"] = responses["accuracy"].mean()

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