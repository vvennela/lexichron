from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from datasets import DatasetDict, load_from_disk
from sklearn.metrics import f1_score
from transformers import AutoTokenizer, Trainer, TrainingArguments

from .config import HEADS, LABEL_MAPS, TrainConfig
from .model import ChronologyNER


class PadCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        def pad(key: str, pad_value: int):
            max_len = max(len(feature[key]) for feature in features)
            return torch.tensor(
                [feature[key] + [pad_value] * (max_len - len(feature[key])) for feature in features],
                dtype=torch.long,
            )

        return {
            "input_ids": pad("input_ids", self.tokenizer.pad_token_id or 0),
            "attention_mask": pad("attention_mask", 0),
            "labels_injury": pad("labels_injury", -100),
            "labels_treat": pad("labels_treat", -100),
            "labels_cause": pad("labels_cause", -100),
            "labels_prog": pad("labels_prog", -100),
        }


def encode_dataset(dataset: DatasetDict, tokenizer, max_len: int) -> DatasetDict:
    def encode_batch(batch):
        encoded = tokenizer(
            batch["tokens"],
            is_split_into_words=True,
            truncation=True,
            max_length=max_len,
            return_offsets_mapping=False,
        )

        def align(word_ids, labels):
            aligned = []
            prev = None
            for word_id in word_ids:
                if word_id is None:
                    aligned.append(-100)
                elif word_id != prev:
                    aligned.append(labels[word_id] if word_id < len(labels) else 0)
                else:
                    aligned.append(-100)
                prev = word_id
            return aligned

        for head in HEADS:
            key = f"labels_{head}"
            encoded[key] = [
                align(encoded.word_ids(i), batch[key][i])
                for i in range(len(batch["tokens"]))
            ]
        return encoded

    return DatasetDict({
        split: dataset[split].map(encode_batch, batched=True, remove_columns=dataset[split].column_names)
        for split in dataset.keys()
    })


def compute_metrics(eval_pred):
    predictions = eval_pred.predictions
    labels = eval_pred.label_ids
    metrics = {}
    f1s = []
    for idx, head in enumerate(HEADS):
        pred = np.argmax(predictions[idx], axis=-1)
        y = labels[idx]
        mask = y != -100
        if not mask.any():
            f1 = 0.0
        else:
            f1 = f1_score(y[mask], pred[mask], labels=[1, 2], average="macro", zero_division=0)
        metrics[f"f1_{head}"] = f1
        f1s.append(f1)
    metrics["f1_macro"] = float(np.mean(f1s)) if f1s else 0.0
    return metrics


def train(config: TrainConfig) -> None:
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    dataset = load_from_disk(str(config.dataset_path))
    if not isinstance(dataset, DatasetDict) or "train" not in dataset:
        split = dataset.train_test_split(test_size=0.1, seed=config.seed)
        dataset = DatasetDict({"train": split["train"], "validation": split["test"]})

    tokenizer = AutoTokenizer.from_pretrained(config.base_model, use_fast=True, add_prefix_space=True)
    encoded = encode_dataset(dataset, tokenizer, config.max_len)
    model = ChronologyNER(
        config.base_model,
        {head: len(LABEL_MAPS[head]) for head in HEADS},
        focal_alpha=config.focal_alpha,
        focal_gamma=config.focal_gamma,
        o_drop_p=config.o_drop_p,
    )

    args = TrainingArguments(
        output_dir=str(config.output_dir),
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.batch_train,
        per_device_eval_batch_size=config.batch_eval,
        num_train_epochs=config.epochs,
        seed=config.seed,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        remove_unused_columns=False,
        label_names=["labels_injury", "labels_treat", "labels_cause", "labels_prog"],
        report_to="none",
        fp16=torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=encoded["train"],
        eval_dataset=encoded["validation"],
        data_collator=PadCollator(tokenizer),
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    trainer.save_model(str(config.output_dir / "best_model"))
    tokenizer.save_pretrained(str(config.output_dir / "best_model"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train LexiChron chronology heads.")
    parser.add_argument("--dataset-path", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--base-model", default="numind/NuNER-v2.0")
    parser.add_argument("--epochs", default=20, type=int)
    parser.add_argument("--learning-rate", default=2e-5, type=float)
    parser.add_argument("--batch-train", default=16, type=int)
    parser.add_argument("--batch-eval", default=16, type=int)
    parser.add_argument("--max-len", default=128, type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train(TrainConfig(
        dataset_path=args.dataset_path,
        output_dir=args.output_dir,
        base_model=args.base_model,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        batch_train=args.batch_train,
        batch_eval=args.batch_eval,
        max_len=args.max_len,
    ))


if __name__ == "__main__":
    main()
