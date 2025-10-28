#v2 change

import os
import json
import yaml
import string
import pandas as pd
from utils import load_yaml, save_gen_results, save_eval_results, get_latest_run_file
from tqdm.auto import tqdm

letters = string.ascii_uppercase


class DataLoader:
    ...

    def load_samples(self):
        data = pd.read_json(path_or_buf=self.data_path, lines=True, encoding="utf-8")
        self.data = data[data["language"] == self.lang]
        print(f"> Loaded {self.task} ({self.lang}) with {len(self.data)} samples")

        # Look for the latest run file for this model and task (if any)
        latest_file = get_latest_run_file(self.task, self.client.model_name)
        if latest_file and os.path.exists(latest_file):
            data = pd.read_json(path_or_buf=latest_file, lines=True, encoding="utf-8")
            data = data[data["lang"] == self.lang]
            print(f"> Found checkpoint with {len(data)}/200 samples (from {os.path.basename(latest_file)})")
            self.data = self.data[~self.data["qid"].isin(data["qid"])]

    ...

    def generate_responses(self):
        print(
            f"> Generating {self.task}-{self.lang} responses for {self.client.model_name}..."
        )

        for idx, sample in tqdm(self.data.iterrows()):
            if self.task == "EU":
                msg = self.prompt.format(
                    scenario=sample["scenario"],
                    subject=sample["subject"],
                    emo_choices=self.rank_choices(sample["emotion_choices"]),
                    cause_choices=self.rank_choices(sample["cause_choices"]),
                )
                response = self.client.gen_response(msg)
                res = {
                    "qid": sample["qid"],
                    "lang": sample["language"],
                    "coarse_category": sample["coarse_category"],
                    "finegrained_category": sample["finegrained_category"],
                    "emo_label": letters[
                        sample["emotion_choices"].index(sample["emotion_label"])
                    ],
                    "emo_answer": response.get("answer_q1", ""),
                    "cause_label": letters[
                        sample["cause_choices"].index(sample["cause_label"])
                    ],
                    "cause_answer": response.get("answer_q2", ""),
                }

            elif self.task == "EA":
                msg = self.prompt.format(
                    scenario=sample["scenario"],
                    subject=sample["subject"],
                    choices=self.rank_choices(sample["choices"]),
                    q_type=sample["question type"],
                )
                response = self.client.gen_response(msg)
                res = {
                    "qid": sample["qid"],
                    "lang": sample["language"],
                    "category": sample["category"],
                    "label": letters[sample["choices"].index(sample["label"])],
                    "answer": response.get("answer", ""),
                }

            save_gen_results(res, self.task, self.client.model_name)

    def load_eval_results(self):
        # Look for latest run file for this model+task
        latest_file = get_latest_run_file(self.task, self.client.model_name)
        if not latest_file or not os.path.exists(latest_file):
            print("No results found! Please run generation first.")
            return None
        else:
            responses = pd.read_json(
                path_or_buf=latest_file, lines=True, encoding="utf-8"
            )
            responses = responses[responses["lang"] == self.lang]
            if len(responses) != 200:
                print(
                    f"> Results are not complete (n = {len(responses)}/200), you should run the model again for missing samples"
                )
            return responses

    ...
