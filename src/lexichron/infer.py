from __future__ import annotations

import argparse
import json
import re
from glob import glob
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

from .config import HEADS, HEAD_TO_CATEGORY, ID2LABEL_MAPS, LABEL_MAPS
from .model import ChronologyNER


def pick_checkpoint(model_dir: Path) -> Path:
    trainer_state = model_dir / "trainer_state.json"
    if trainer_state.exists():
        try:
            state = json.loads(trainer_state.read_text())
            best = state.get("best_model_checkpoint")
            if best and Path(best).exists():
                return Path(best)
        except Exception:
            pass
    if (model_dir / "model.safetensors").exists():
        return model_dir
    if (model_dir / "best_model" / "model.safetensors").exists():
        return model_dir / "best_model"
    checkpoints = sorted(
        glob(str(model_dir / "checkpoint-*")),
        key=lambda path: int(re.findall(r"checkpoint-(\d+)", path)[0]) if re.findall(r"checkpoint-(\d+)", path) else -1,
    )
    if checkpoints:
        return Path(checkpoints[-1])
    raise FileNotFoundError(f"No model.safetensors or checkpoint-* directory found under {model_dir}")


def bio_cleanup(pred_ids: list[int], id2tag: dict[int, str]) -> list[int]:
    cleaned = pred_ids[:]
    prev = "O"
    for idx, pred_id in enumerate(cleaned):
        tag = id2tag.get(pred_id, "O")
        if tag.startswith("I-"):
            label = tag[2:]
            if prev not in (f"B-{label}", f"I-{label}"):
                for candidate_id, candidate_label in id2tag.items():
                    if candidate_label == f"B-{label}":
                        cleaned[idx] = candidate_id
                        tag = candidate_label
                        break
        prev = tag
    return cleaned


def extract_spans(tokens: list[str], pred_ids: list[int], id2tag: dict[int, str], tokenizer) -> list[dict]:
    spans = []
    idx = 0
    while idx < len(pred_ids):
        tag = id2tag.get(pred_ids[idx], "O")
        if not tag.startswith("B-"):
            idx += 1
            continue
        label = tag[2:]
        end = idx + 1
        while end < len(pred_ids) and id2tag.get(pred_ids[end], "O") == f"I-{label}":
            end += 1
        spans.append({
            "text": tokenizer.convert_tokens_to_string(tokens[idx:end]).strip(),
            "label": label,
            "start_token": idx,
            "end_token": end,
        })
        idx = end
    return spans


class ChronBert:
    """Convenience wrapper for the LexiChron chronology span model."""

    def __init__(self, model_dir: Path, base_model: str = "numind/NuNER-v2.0", device: str = "auto"):
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.checkpoint = pick_checkpoint(model_dir)
        tokenizer_source = self.checkpoint if (self.checkpoint / "tokenizer_config.json").exists() else base_model
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, use_fast=True, add_prefix_space=True)
        self.model = ChronologyNER(base_model, {head: len(LABEL_MAPS[head]) for head in HEADS})
        state = load_file(str(self.checkpoint / "model.safetensors"), device="cpu")
        self.model.load_state_dict(state, strict=False)
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def predict(self, text: str, max_len: int = 128) -> dict:
        words = text.split()
        encoded = self.tokenizer(
            words,
            is_split_into_words=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        ).to(self.device)
        logits = self.model(encoded["input_ids"], encoded["attention_mask"])["logits"]
        tokens = self.tokenizer.convert_ids_to_tokens(encoded["input_ids"][0])
        results = {}
        for head, head_logits in zip(HEADS, logits):
            pred_ids = torch.argmax(head_logits, dim=-1).squeeze(0).tolist()
            id2tag = ID2LABEL_MAPS[head]
            pred_ids = bio_cleanup(pred_ids, id2tag)
            results[HEAD_TO_CATEGORY[head]] = extract_spans(tokens, pred_ids, id2tag, self.tokenizer)
        return {
            "checkpoint": str(self.checkpoint),
            "tokens": tokens,
            "spans": results,
        }


LexiChronModel = ChronBert


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LexiChron chronology-head inference.")
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--text", type=str)
    parser.add_argument("--text-file", type=Path)
    parser.add_argument("--base-model", default="numind/NuNER-v2.0")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-len", default=128, type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.text_file:
        text = args.text_file.read_text(encoding="utf-8")
    elif args.text:
        text = args.text
    else:
        raise SystemExit("Provide --text or --text-file.")
    model = ChronBert(args.model_dir, base_model=args.base_model, device=args.device)
    print(json.dumps(model.predict(text, max_len=args.max_len), indent=2))


if __name__ == "__main__":
    main()
