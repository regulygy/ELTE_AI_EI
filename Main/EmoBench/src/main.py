import argparse
import os
import numpy as np
from random import seed
from data import DataLoader
from model import LLM
from batch import Batch

# Set random seeds for reproducibility
seed(1234)
np.random.seed(1234)

# Supported tasks -> Emotional Understanding (EU) and Emotional Application (EA)
TASKS = ["EU", "EA"]
# Supported languages -> English (en) and Chinese (zh)
LANGS = ["en", "zh"]
RESONING = ["minimal","low", "medium", "high"]


if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_type",
        type=str,
        default="openai",
        choices=["openai", "openai-compatible", "HF"],
    )
    parser.add_argument("--model_path", type=str, default="gpt-5-nano")
    parser.add_argument("--model_family", type=str, choices=["None", "OpenAI", "Google", "Anthropic", "other"],default="OpenAI")
    parser.add_argument("--lang", type=str, default="all", choices=LANGS + ["all"])
    parser.add_argument("--task", type=str, default="all", choices=TASKS + ["all"])
    parser.add_argument("--device", type=int, default=-1)
    parser.add_argument("--iter_num", type=int, default=3)
    parser.add_argument("--num_retries", type=int, default=5)
    parser.add_argument("--create_batch", action="store_true", default=False)
    parser.add_argument("--use_cot", action="store_true", default=False)
    parser.add_argument("--reasoning", type = str, default="medium", choices=RESONING, help= """reasoning effort on openai 5 models:("minimal","low", "medium", "high") """ )
    parser.add_argument("--batch_path", type = str, default = None, help = """Put a valid path from colab here should start with:/content/[...]  """)
    parser.add_argument("--use_ecot",
        type=str,
        choices=["None", "lazarus", "panksepp", "budha", "frankl", "ET"],  # Add your desired ECOT variations
        default="None",
        help="ECOT prompt variation to use. Empty string means no ECOT."
    )
    parser.add_argument("--eval_only", action="store_true", default=False)
    args = parser.parse_args()

    # branch in local vs batch creation
    if args.create_batch and not args.eval_only:
        if args.model_family == "OpenAI":
            batch = Batch(use_cot=args.use_cot,
                use_ecot= args.use_ecot,
                model_type =args.model_type,
                model_path= args.model_path, 
                task=args.task, 
                lang=args.lang, 
                data_path="data",  
                eval_only=args.eval_only,
                reasoning = args.reasoning,
                batch_path = args.batch_path)
            batch.write_batch()
        elif args.model_family == "Google":
            batch = Batch(use_cot=args.use_cot,
                use_ecot= args.use_ecot,
                model_type =args.model_type,
                model_path= args.model_path, 
                task=args.task, 
                lang=args.lang, 
                data_path="data",  
                eval_only=args.eval_only,
                reasoning = args.reasoning,
                batch_path = args.batch_path)
            batch.write_batch_Google()
        elif args.model_family == "Anthropic":
            batch = Batch(use_cot=args.use_cot,
                use_ecot= args.use_ecot,
                model_type =args.model_type,
                model_path= args.model_path, 
                task=args.task, 
                lang=args.lang, 
                data_path="data",  
                eval_only=args.eval_only,
                reasoning = args.reasoning,
                batch_path = args.batch_path)
            batch.write_batch_Anthropic()

    elif args.create_batch and args.eval_only :
        # run batch eval
        if not args.batch_path or not str(args.batch_path).strip():
            parser.error("--batch_path is required when using --create_batch with --eval_only.")
        if not os.path.exists(args.batch_path):
            parser.error(f"--batch_path does not exist: {args.batch_path}")
        print(f"Running batch evaluation from: {args.batch_path}")
        
        if args.model_family == "OpenAI":
            batch = Batch(use_cot=args.use_cot,
                use_ecot= args.use_ecot,
                model_type =args.model_type,
                model_path= args.model_path, 
                task=args.task, 
                lang=args.lang, 
                data_path="data",  
                eval_only=args.eval_only,
                reasoning = args.reasoning,
                batch_path = args.batch_path)
            batch.batch_eval()
        if args.model_family == "Google" or "Anthropic":
            batch = Batch(use_cot=args.use_cot,
                use_ecot= args.use_ecot,
                model_type =args.model_type,
                model_path= args.model_path, 
                task=args.task, 
                lang=args.lang, 
                data_path="data",  
                eval_only=args.eval_only,
                reasoning = args.reasoning,
                batch_path = args.batch_path)
            batch.batch_eval()
        
    else:
    # Initialize the LLM
        llm = LLM(
            model_type=args.model_type,
            model_path=args.model_path,
            num_retries=args.num_retries,
            device=args.device,
            use_cot=args.use_cot,
            use_ecot = args.use_ecot,
            eval_only=args.eval_only,
        )
        for task in TASKS if args.task == "all" else [args.task]:
            use_cot=args.use_cot,
            use_ecot = args.use_ecot
            for lang in LANGS if args.lang == "all" else [args.lang]:
                if not args.eval_only:
                    llm.init_prompt(task, lang)
                dataloader = DataLoader(use_cot, use_ecot,
                    model=llm, task=task, lang=lang, eval_only=args.eval_only
                )
                dataloader.iterate_samples(use_cot,use_ecot)
