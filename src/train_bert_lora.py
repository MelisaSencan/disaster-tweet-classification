"""Run the BERT LoRA smoke test or an explicitly requested holdout experiment."""

from src.train_bert import main

if __name__ == "__main__":
    main("bert_lora")
