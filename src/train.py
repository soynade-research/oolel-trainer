from src.arguments import build_parser

from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from src.training_config import build_sft_config_kwargs, validate_dataset_schema


class OolelTrainer:
    def __init__(self, args):
        self.args = args

        self.tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            args.model_name_or_path,
            device_map="auto",
            torch_dtype="auto",
            attn_implementation=args.attn_implementation,
        )

    def load_data(self):
        dataset = load_dataset(self.args.dataset_name)
        return validate_dataset_schema(dataset)

    def train(self):
        dataset = self.load_data()

        training_args = SFTConfig(
            **build_sft_config_kwargs(self.args, dataset, self.model.dtype)
        )

        # SFTTrainer handles chat-template formatting automatically when
        # the dataset contains a 'messages' column (list of dicts with role/content).
        trainer = SFTTrainer(
            model=self.model,
            args=training_args,
            train_dataset=dataset["train"],
            eval_dataset=dataset.get("validation"),
            processing_class=self.tokenizer,
        )

        trainer.train()
        trainer.save_model(self.args.output_dir)
        self.tokenizer.save_pretrained(self.args.output_dir)

        if self.args.hub_model_id:
            trainer.push_to_hub()


if __name__ == "__main__":
    args = build_parser().parse_args()
    OolelTrainer(args).train()
