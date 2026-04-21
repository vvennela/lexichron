# Benchmarks And Metrics

## Chronology 4-Head Model

| Head | Labels | Metric |
|---|---|---|
| Injury | `O`, `B-Injury`, `I-Injury` | macro F1 |
| Treatment | `O`, `B-Treatment`, `I-Treatment` | macro F1 |
| Cause | `O`, `B-Cause`, `I-Cause` | macro F1 |
| Prognosis | `O`, `B-Prognosis`, `I-Prognosis` | macro F1 |
| Overall | all four heads | `f1_macro` |

Training selects the best checkpoint by `f1_macro`.

```python
{
  "f1_injury": "...",
  "f1_treat": "...",
  "f1_cause": "...",
  "f1_prog": "...",
  "f1_macro": "mean(f1_injury, f1_treat, f1_cause, f1_prog)"
}
```

## Silver-Label Span Selection

| Category | Similarity Threshold |
|---|---:|
| Injury | `0.80` |
| Treatment | `0.75` |
| Cause | `0.60` |
| Prognosis | `0.60` |

FAISS classification uses mutual exclusion across the four categories and requires the winning category to beat the runner-up by:

```text
margin_delta = 0.08
```

## Dataset Builder Outputs

```text
chronology_checkpoints/
  notes_stats.json
  candidate_spans.json
  faiss_accept_log.json
  classified_spans.json
  llm_decisions_cause.json
  llm_decisions_prognosis.json
  injury_bio_data.json
  treatment_bio_data.json
  cause_bio_data.json
  prognosis_bio_data.json
  hf_dataset_4head/
  run_meta.json
```

## Example Inference Inputs

```text
Crash
```

```text
Restrained driver in high-speed MVA with severe back pain and right leg weakness. MRI showed L4-L5 disc extrusion. ORIF right ankle was performed. Non-weight bearing for six weeks.
```

## Example Output Shape

```json
{
  "spans": {
    "Injury": [
      {
        "text": "L4-L5 disc extrusion",
        "label": "Injury",
        "start_token": 12,
        "end_token": 17
      }
    ],
    "Treatment": [
      {
        "text": "ORIF right ankle",
        "label": "Treatment",
        "start_token": 18,
        "end_token": 22
      }
    ],
    "Cause": [
      {
        "text": "high-speed MVA",
        "label": "Cause",
        "start_token": 4,
        "end_token": 8
      }
    ],
    "Prognosis": [
      {
        "text": "Non-weight bearing for six weeks",
        "label": "Prognosis",
        "start_token": 25,
        "end_token": 31
      }
    ]
  }
}
```

## Surgery NER Experiment

The notebook also includes a single-head CRF surgery/specialty experiment with these metrics:

```python
{
  "token_f1": "...",
  "accuracy": "...",
  "entity_f1": "...",
  "entity_precision": "...",
  "entity_recall": "..."
}
```

The collapsed surgery-span variant reports:

```python
{
  "token_f1": "...",
  "accuracy": "...",
  "specific_entity_f1": "...",
  "specific_entity_precision": "...",
  "specific_entity_recall": "...",
  "surgery_entity_f1": "...",
  "surgery_precision": "...",
  "surgery_recall": "..."
}
```

Training selects the best collapsed surgery checkpoint by:

```text
surgery_entity_f1
```
