import os
import yaml
import json
import string
import re
from utils import load_yaml
from pathlib import Path
from datetime import datetime
import pandas as pd



class Batch:
  
    def __init__(self, use_cot, use_ecot,
               model_type ="openai",
               model_path= "gpt-5-nano", 
               task="all", 
               lang="en", 
               data_path="data",  
               eval_only=False, reasoning= "medium" ):
  
        self.use_cot = use_cot
        self.use_ecot = use_ecot
        self.model_type = model_type
        self.model_path = model_path
        self.task = task 
        self.lang= lang
        self.eval_only = eval_only
        
        self.data_path = f"/content/ELTE_ECOT/Main/EmoBench/{data_path}/{task}.jsonl"
        self.prompts = load_yaml("/content/ELTE_ECOT/Main/EmoBench/src/configs/prompts.yaml")
        self.responses = load_yaml("/content/ELTE_ECOT/Main/EmoBench/src/configs/response.yaml")
        self.EA_dir = "/content/ELTE_ECOT/Main/EmoBench/data/EA.jsonl"
        self.EU_dir  = "/content/ELTE_ECOT/Main/EmoBench/data/EU.jsonl"
        self.letters = string.ascii_uppercase
        self.reasoning = reasoning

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
                
                qformat= self.responses["EU"]["en"]
                if subver != None :
                    COT = self.responses[ver][subver][self.lang]
                elif subver == None :
                    COT = self.responses[ver][self.lang]

                sys_prompt =  self.prompts["sys"][self.lang]

                task_prompt = f"{scenario}, ## Question 1: What emotion(s) would {subject} ultimately feel in this situation?  ## Choices for Question 1: {emo_choices} ## Question 2: Why would {subject} feel these emotions in this situation? ## Choices for Question 2: {c_choices}; {COT};  {reson};  {qformat} "

                with open(batch_dir, "a", encoding="utf-8") as f:
                    payload = {
                        "custom_id": f"EU_{qid}",
                        "method": "POST",
                        "url": "/v1/chat/completions",
                        "body": {
                            "model": self.model_path,
                            "reasoning": reasoning,
                            "max_output_tokens": tokens,           # keep as int if it's numeric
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
                
                qformat= self.responses["EA"]["en"]
                if subver != None :
                    COT = self.responses[ver][subver][self.lang]
                elif subver == None :
                    COT = self.responses[ver][self.lang]

                sys_prompt =  self.prompts["sys"][self.lang]

                task_prompt = f"{scenario}, ## Scenario {scenario} ## Question: In this scenario, what is the most effective {q_type} for {subject}? ## Choices: {choices} ;{COT}; {reson}; {qformat}"
                
                
                    payload = {
                        "custom_id": f"EA_{qid}",
                        "method": "POST",
                        "url": "/v1/chat/completions",
                        "body": {
                            "model": self.model_path,
                            "reasoning": reasoning,
                            "max_output_tokens": tokens,           # keep as int if it's numeric
                            "messages": [
                                {"role": "system", "content": sys_prompt},
                                {"role": "user", "content": task_prompt},
                            ],
                        },
                    }

                    f.write(json.dumps(payload, ensure_ascii=False))
                    f.write("\n")

        print("batch finished, please check before uploading, check check")
