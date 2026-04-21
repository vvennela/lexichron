# LexiChron

LexiChron extracts chronology-relevant spans from medical records.

It is built around **ChronBert**, a NuNER-based multi-head model for identifying:

- **Injury**
- **Treatment**
- **Cause**
- **Prognosis**

The goal is to help turn long medical records into cited medical chronologies.

## Why This Exists

Medical chronology work is slow and inconsistent. Field feedback from practitioners suggested that manual chronology extraction is often around 80% accurate depending on reviewer experience and record quality.

In internal validation, LexiChron reached up to **0.88 F1** on a targeted chronology extraction task.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
```

Install SciSpaCy models if you want to build datasets:

```bash
pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_core_sci_md-0.5.4.tar.gz
pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_ner_bc5cdr_md-0.5.4.tar.gz
```

## Use ChronBert

```python
from pathlib import Path
from lexichron import ChronBert

model = ChronBert(Path("outputs/chronology_4head"))

result = model.predict(
    "Restrained driver in high-speed MVA. MRI showed L4-L5 disc extrusion. "
    "ORIF right ankle was performed. Non-weight bearing for six weeks."
)

print(result["spans"])
```

Example output:

```json
{
  "Injury": [
    {"text": "L4-L5 disc extrusion", "label": "Injury"}
  ],
  "Treatment": [
    {"text": "ORIF right ankle", "label": "Treatment"}
  ],
  "Cause": [
    {"text": "high-speed MVA", "label": "Cause"}
  ],
  "Prognosis": [
    {"text": "Non-weight bearing for six weeks", "label": "Prognosis"}
  ]
}
```

CLI:

```bash
lexichron-infer \
  --model-dir outputs/chronology_4head \
  --text-file examples/medical_record_excerpt.txt
```

## Build A Dataset

LexiChron can build a silver-labeled BIO dataset from clinical summaries and taxonomy/seed files.

```bash
lexichron-build-dataset \
  --output-dir artifacts/chronology_dataset \
  --summaries-file data/clinical_notes_dataset.json \
  --taxonomy-file data/taxonomy.json \
  --treatment-file data/treat_tax.json \
  --cause-file data/causes_tax.json \
  --prognosis-file data/prog_tax.json
```

With LLM validation for Cause and Prognosis:

```bash
export OPENAI_API_KEY=...

lexichron-build-dataset \
  --output-dir artifacts/chronology_dataset \
  --summaries-file data/clinical_notes_dataset.json \
  --taxonomy-file data/taxonomy.json \
  --treatment-file data/treat_tax.json \
  --cause-file data/causes_tax.json \
  --prognosis-file data/prog_tax.json \
  --validate-llm
```

## Train

```bash
lexichron-train \
  --dataset-path artifacts/chronology_dataset/hf_dataset_4head \
  --output-dir outputs/chronology_4head \
  --epochs 20
```

## Metrics

Chronology-head internal validation:

| Head | Best F1 |
|---|---:|
| Injury | ~0.89 |
| Treatment | ~0.77 |
| Cause | ~0.77 |
| Prognosis | ~0.61 |
| Macro | ~0.76 |

See [benchmarks/README.md](benchmarks/README.md) for metrics, dataset outputs, and example output shape.

## Intended Pipeline

ChronBert extracts relevant fact spans. A full chronology system should then:

1. Parse page, date, provider, and section anchors.
2. Run ChronBert over pages or note sections.
3. Attach each span to the nearest reliable date and citation.
4. Sort by normalized date.
5. Export timeline rows.

Example final row:

```json
{
  "date": "2024-03-16",
  "category": "Treatment",
  "fact_text": "ORIF right ankle fracture with syndesmotic fixation",
  "page": "Page 4",
  "section": "Operative Report"
}
```

## Limitations

- This is a research/prototype model, not medical advice.
- Training data is silver-labeled unless manually audited.
- The model extracts spans; it does not by itself guarantee correct date/page anchoring.
- Do not commit API keys, AWS keys, patient records, or private model artifacts.

## Improvements

Planned improvements include training and evaluation with more real-world medical text through PubMed-derived data, stronger date/page anchoring, and better recognition quality. The target is consistent **0.90+ F1** across chronology heads.
