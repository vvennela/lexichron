from __future__ import annotations

import argparse
import os
import random
import time
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import spacy
import torch
from datasets import Dataset, DatasetDict
from flashtext import KeywordProcessor
from openai import OpenAI
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from transformers import AutoTokenizer

from .config import BuildConfig, CATEGORIES, CATEGORY_TO_HEAD, LABEL_MAPS
from .io import file_hash, load_clinical_notes, load_json, save_json


def _collect_strings(value: Any) -> list[str]:
    strings: list[str] = []
    if isinstance(value, str):
        text = value.strip()
        if text:
            strings.append(text)
    elif isinstance(value, dict):
        for key in ("text", "phrase", "name", "type", "label"):
            if key in value and isinstance(value[key], str):
                text = value[key].strip()
                if text:
                    strings.append(text)
        for item in value.values():
            strings.extend(_collect_strings(item))
    elif isinstance(value, list):
        for item in value:
            strings.extend(_collect_strings(item))
    return strings


def load_taxonomies(config: BuildConfig) -> dict[str, list[str]]:
    injury = sorted(set(_collect_strings(load_json(config.taxonomy_file))))

    def load_seed_file(path: Path, preferred_key: str) -> list[str]:
        data = load_json(path)
        if isinstance(data, dict) and preferred_key in data:
            return sorted(set(_collect_strings(data[preferred_key])))
        return sorted(set(_collect_strings(data)))

    return {
        "Injury": injury,
        "Treatment": load_seed_file(config.treatment_file, "TREATMENT"),
        "Cause": load_seed_file(config.cause_file, "CAUSE"),
        "Prognosis": load_seed_file(config.prognosis_file, "PROGNOSIS"),
    }


def extract_spans_dual_spacy(
    nlp_general,
    nlp_biomed,
    texts: list[str],
    batch_size: int,
) -> list[str]:
    spans: set[str] = set()
    for label, nlp in (("general", nlp_general), ("biomed", nlp_biomed)):
        for doc in tqdm(nlp.pipe(texts, batch_size=batch_size), total=len(texts), desc=f"spaCy spans ({label})"):
            for ent in doc.ents:
                text = ent.text.strip()
                if len(text) >= 3 and not text.isdigit():
                    spans.add(text)
    return sorted(spans)


def build_category_index(phrases: list[str], embedder: SentenceTransformer, batch_size: int):
    phrases = [phrase for phrase in phrases if phrase]
    if not phrases:
        return None, []
    embeddings = embedder.encode(
        phrases,
        convert_to_tensor=False,
        batch_size=min(batch_size, len(phrases)),
        show_progress_bar=True,
        normalize_embeddings=True,
    ).astype("float32")
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index, phrases


def classify_spans_faiss(
    spans: list[str],
    category_indexes: dict[str, tuple[faiss.IndexFlatIP | None, list[str]]],
    embedder: SentenceTransformer,
    threshold_map: dict[str, float],
    margin_delta: float,
    embed_batch: int,
    output_dir: Path,
) -> dict[str, list[str]]:
    spans = list(dict.fromkeys(span.strip() for span in spans if span and span.strip()))
    results = {category: [] for category in CATEGORIES}
    if not spans:
        return results

    span_embeddings = embedder.encode(
        spans,
        convert_to_tensor=False,
        batch_size=embed_batch,
        show_progress_bar=True,
        normalize_embeddings=True,
    ).astype("float32")

    sims_by_category: dict[str, np.ndarray] = {}
    for category in tqdm(CATEGORIES, desc="Scoring categories"):
        index, _ = category_indexes.get(category, (None, []))
        if index is None:
            sims_by_category[category] = np.full((len(spans),), -1.0, dtype=np.float32)
            continue
        sims, _ = index.search(span_embeddings, k=1)
        sims_by_category[category] = sims[:, 0]

    matrix = np.stack([sims_by_category[category] for category in CATEGORIES], axis=1)
    accept_log = []
    for idx, span in enumerate(tqdm(spans, desc="Selecting category")):
        row = matrix[idx]
        order = np.argsort(-row)
        best_idx = int(order[0])
        second_idx = int(order[1]) if len(order) > 1 else None
        best_category = CATEGORIES[best_idx]
        best_sim = float(row[best_idx])
        second_sim = float(row[second_idx]) if second_idx is not None else -1.0
        if best_sim < threshold_map.get(best_category, 0.0):
            continue
        if best_sim - second_sim < margin_delta:
            continue
        results[best_category].append(span)
        accept_log.append({
            "span": span,
            "winner": best_category,
            "similarity": round(best_sim, 4),
            "runnerup_similarity": round(second_sim, 4),
        })

    for category in results:
        results[category] = sorted(set(results[category]))
    save_json(accept_log, output_dir / "faiss_accept_log.json")
    return results


def _sentence_context(text: str, span: str, context_chars: int) -> str | None:
    pos = text.find(span)
    if pos < 0:
        return None
    start = max(0, pos - context_chars)
    end = min(len(text), pos + len(span) + context_chars)
    return text[start:end].strip()


def llm_validate_spans(
    spans: list[str],
    category: str,
    texts: list[str],
    client: OpenAI,
    model: str,
    context_chars: int,
    output_dir: Path,
) -> list[str]:
    if not spans:
        return []
    rubrics = {
        "Cause": "An initiating mechanism or antecedent event that leads to injury or illness, not a diagnosis or treatment.",
        "Prognosis": "An anticipated outcome, recovery outlook, status, or future functional expectation, not a treatment plan.",
    }
    rubric = rubrics.get(category, f"A span that strictly represents {category}.")
    contexts: dict[str, str] = {}
    remaining = set(spans)
    for text in tqdm(texts, desc=f"Indexing {category} contexts"):
        if not remaining:
            break
        for span in list(remaining):
            context = _sentence_context(text, span, context_chars)
            if context:
                contexts[span] = context
                remaining.remove(span)

    validated: list[str] = []
    decisions = []
    for span, context in tqdm(contexts.items(), desc=f"LLM validating {category}"):
        prompt = (
            "You are validating one clinical span.\n"
            f"Definition: {rubric}\n"
            f"Answer YES only if the span truly represents {category}. Otherwise answer NO.\n"
            "Return exactly one token: YES or NO.\n\n"
            f"Context:\n{context}\n\nSpan: {span}"
        )
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=3,
                temperature=0,
            )
            answer = response.choices[0].message.content.strip().upper().rstrip(".")
        except Exception as exc:
            decisions.append({"span": span, "error": str(exc)})
            continue
        decisions.append({"span": span, "answer": answer})
        if answer == "YES":
            validated.append(span)
        time.sleep(0.05)

    save_json(decisions, output_dir / f"llm_decisions_{category.lower()}.json")
    return sorted(set(validated))


def create_bio_dataset(
    category: str,
    spans: list[str],
    texts: list[str],
    tokenizer,
    window_chars: int,
    window_stride: int,
) -> list[dict]:
    if not spans:
        return []
    processor = KeywordProcessor(case_sensitive=False)
    processor.non_word_boundaries.update(set("-/()"))
    for span in dict.fromkeys(spans):
        processor.add_keyword(span, category)

    records: list[dict] = []
    emitted: set[tuple[int, int, int]] = set()
    for doc_idx, text in enumerate(tqdm(texts, desc=f"BIO windows for {category}")):
        matches = []
        for _kw, start, end in processor.extract_keywords(text, span_info=True):
            matches.append((int(start), int(end), category))
        if not matches:
            continue
        matches.sort(key=lambda item: (item[0], item[1]))

        starts = list(range(0, max(1, len(text) - window_chars + 1), window_stride))
        final_start = max(0, len(text) - window_chars)
        if final_start not in starts:
            starts.append(final_start)

        for window_start in starts:
            window_end = min(len(text), window_start + window_chars)
            window_text = text[window_start:window_end]
            local = []
            for start, end, _ in matches:
                key = (doc_idx, start, end)
                if key in emitted or end <= window_start or start >= window_end:
                    continue
                local.append((max(0, start - window_start), min(window_end - window_start, end - window_start), key))
            if not local:
                continue

            encoding = tokenizer(
                window_text,
                return_offsets_mapping=True,
                add_special_tokens=False,
                truncation=True,
                max_length=window_chars,
            )
            tokens = encoding.tokens()
            offsets = encoding["offset_mapping"]
            labels = ["O"] * len(tokens)
            newly_labeled = set()
            for start, end, key in local:
                first = True
                labeled = False
                for idx, (tok_start, tok_end) in enumerate(offsets):
                    if tok_end > start and tok_start < end:
                        labels[idx] = f"B-{category}" if first else f"I-{category}"
                        first = False
                        labeled = True
                if labeled:
                    newly_labeled.add(key)
            if any(label.startswith("B-") for label in labels):
                records.append({"tokens": tokens, "labels": labels})
                emitted.update(newly_labeled)
    return records


def merge_head_datasets(output_dir: Path, validation_size: float = 0.1, seed: int = 42) -> DatasetDict:
    examples = []
    for category in CATEGORIES:
        path = output_dir / f"{category.lower()}_bio_data.json"
        if not path.exists():
            continue
        head = CATEGORY_TO_HEAD[category]
        label_map = LABEL_MAPS[head]
        for row in load_json(path):
            tokens = row["tokens"]
            labels_here = [label_map[label] for label in row["labels"]]
            labels = {
                "labels_injury": [0] * len(tokens),
                "labels_treat": [0] * len(tokens),
                "labels_cause": [0] * len(tokens),
                "labels_prog": [0] * len(tokens),
            }
            labels[f"labels_{head}"] = labels_here
            examples.append({"tokens": tokens, **labels})

    if not examples:
        raise ValueError("No BIO examples found to merge.")
    dataset = Dataset.from_list(examples)
    split = dataset.train_test_split(test_size=validation_size, seed=seed)
    return DatasetDict({"train": split["train"], "validation": split["test"]})


def build_dataset(config: BuildConfig, validate_llm: bool = False) -> None:
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    config.output_dir.mkdir(parents=True, exist_ok=True)

    notes = load_clinical_notes(config.summaries_file)
    save_json({"count": len(notes), "summaries_sha256": file_hash(config.summaries_file)}, config.output_dir / "notes_stats.json")

    nlp_general = spacy.load(config.spacy_general)
    nlp_biomed = spacy.load(config.spacy_biomed)
    embedder = SentenceTransformer(config.embedder)
    tokenizer = AutoTokenizer.from_pretrained(config.tokenizer, use_fast=True)

    spans_path = config.output_dir / "candidate_spans.json"
    if spans_path.exists():
        candidate_spans = load_json(spans_path)
    else:
        candidate_spans = extract_spans_dual_spacy(nlp_general, nlp_biomed, notes, config.spacy_batch)
        save_json(candidate_spans, spans_path)

    taxonomies = load_taxonomies(config)
    category_indexes = {
        category: build_category_index(phrases, embedder, config.embed_batch)
        for category, phrases in taxonomies.items()
    }

    classified_path = config.output_dir / "classified_spans.json"
    if classified_path.exists():
        classified_spans = load_json(classified_path)
    else:
        classified_spans = classify_spans_faiss(
            candidate_spans,
            category_indexes,
            embedder,
            config.sim_thresholds,
            config.margin_delta,
            config.embed_batch,
            config.output_dir,
        )

    if validate_llm:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is required for --validate-llm.")
        client = OpenAI(api_key=api_key)
        for category in ("Cause", "Prognosis"):
            decision_file = config.output_dir / f"llm_decisions_{category.lower()}.json"
            if decision_file.exists():
                decisions = load_json(decision_file)
                classified_spans[category] = sorted({row["span"] for row in decisions if row.get("answer") == "YES"})
            else:
                classified_spans[category] = llm_validate_spans(
                    classified_spans.get(category, []),
                    category,
                    notes,
                    client,
                    config.llm_model,
                    100,
                    config.output_dir,
                )

    save_json(classified_spans, classified_path)

    for category in CATEGORIES:
        path = config.output_dir / f"{category.lower()}_bio_data.json"
        if path.exists():
            continue
        records = create_bio_dataset(
            category,
            classified_spans.get(category, []),
            notes,
            tokenizer,
            config.window_chars,
            config.window_stride,
        )
        save_json(records, path)

    dataset = merge_head_datasets(config.output_dir, seed=config.seed)
    dataset.save_to_disk(str(config.output_dir / "hf_dataset_4head"))
    save_json({
        "categories": list(CATEGORIES),
        "label_maps": LABEL_MAPS,
        "thresholds": config.sim_thresholds,
        "margin_delta": config.margin_delta,
    }, config.output_dir / "run_meta.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build LexiChron chronology BIO dataset.")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--summaries-file", required=True, type=Path)
    parser.add_argument("--taxonomy-file", required=True, type=Path)
    parser.add_argument("--treatment-file", required=True, type=Path)
    parser.add_argument("--cause-file", required=True, type=Path)
    parser.add_argument("--prognosis-file", required=True, type=Path)
    parser.add_argument("--spacy-general", default="en_core_sci_md")
    parser.add_argument("--spacy-biomed", default="en_ner_bc5cdr_md")
    parser.add_argument("--embedder", default="sentence-transformers/all-mpnet-base-v2")
    parser.add_argument("--tokenizer", default="numind/NuNER-v2.0")
    parser.add_argument("--validate-llm", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = BuildConfig(
        output_dir=args.output_dir,
        summaries_file=args.summaries_file,
        taxonomy_file=args.taxonomy_file,
        treatment_file=args.treatment_file,
        cause_file=args.cause_file,
        prognosis_file=args.prognosis_file,
        spacy_general=args.spacy_general,
        spacy_biomed=args.spacy_biomed,
        embedder=args.embedder,
        tokenizer=args.tokenizer,
    )
    build_dataset(config, validate_llm=args.validate_llm)


if __name__ == "__main__":
    main()
