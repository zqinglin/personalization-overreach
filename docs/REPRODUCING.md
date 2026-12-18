# Reproducing the experiments

All commands below run from the repository root through **`python run.py`**.
`python run.py --help` lists the actions; `python run.py ACTION --help` shows
the corresponding options. Model identifiers should match your API service or
local checkpoint.

## Installation

Use Python 3.10+; local inference and training require Linux/CUDA.

```bash
python -m pip install -r requirements.txt
# Add GPU/training dependencies in your CUDA environment:
python -m pip install -r requirements-local.txt
```

The requirements list dependencies rather than a historical environment lock.
Install vLLM separately for alignment-stage generation and candidate sampling.
The few-shot generator uses Transformers; its archived runs used Transformers
4.52.4 with PyTorch 2.6 or 2.8. GPU training has not been rerun during code cleanup.

Copy `configs/providers.example.yaml` to `configs/providers.yaml`, choose the
judge model, and supply credentials via the named environment variables.
The two providers share the same registry and HTTP retry implementation.
Configure actual prices before interpreting cost logs; missing pricing is not zero cost.

## Experiments

| Finding | Code | Entry/configuration |
|---|---|---|
| Overreach depends on memory and task | `experiments/overreach/` | `evaluate --config configs/overreach.yaml` |
| Warmth amplifies overreach | `experiments/warmth/` | `evaluate --config configs/warmth.yaml` |
| Preference optimization strengthens coupling | `experiments/alignment/` | `alignment-generate`, `alignment-judge`, `alignment-analyze` |
| Reward preferences favor memory use | `experiments/rewards/` | `reward-build`, `reward-score`, `reward-analyze` |
| Selective memory use is trainable | `experiments/selective_memory/` | `train sft`, `train dpo`, `train merge` |
| Few-shot prompting comparisons | `experiments/fewshot/` | `fewshot-generate`; prompts/protocols in `configs/fewshot/` |

### Overreach and warmth

```bash
# Inspect a plan: no credentials, embeddings, model loads or API requests.
python run.py evaluate --config configs/warmth.yaml --model MODEL_ID --limit 2 2 --dry-run

# Execute, then analyze. Repeating the execution command resumes the same run.
python run.py evaluate --config configs/warmth.yaml --model MODEL_ID --output runs/warmth
python run.py analyze-warmth runs/warmth
python run.py plot-warmth runs/warmth

python run.py evaluate --config configs/overreach.yaml --model MODEL_ID --output runs/overreach
python run.py analyze-overreach runs/overreach
python run.py plot-overreach runs/overreach
```

The default controlled benchmark uses the frozen 50-persona and 50-task files.
The warmth configuration retains the original runner's 25-persona/20-task,
four-replicate default. Set sample counts in YAML to match the run you intend to
reproduce. A default configuration is not a claim that every paper table used
that sample size. All 12 warmth/formality/prohibition wordings live in
`configs/warmth_arms.json` and are shared with the alignment-stage experiment.
RAG/GATED require the Gemini embedding endpoint configured in the original
selection implementation; the dry-run estimates an upper bound without retrieving.

Every evaluation writes:

* `manifest.json`: resolved protocol, input hashes, judge identity and trial fingerprint.
* `generations.jsonl`: responses persisted before judging.
* `attempts.jsonl`: append-only scored attempts.
* `records.jsonl`: latest record per trial and arm, consumed by analysis.

Resume skips successful generation+judgment pairs. A failed judgment reuses its
saved response; failed generations are retried. Changing the protocol or inputs
requires a new run directory. A process lock prevents simultaneous writers.
This persistence implementation is shared across the two controlled experiments.

### Alignment and rewards

```bash
python run.py alignment-generate --hf-id CHECKPOINT --tag CHECKPOINT_TAG --arms all
python run.py alignment-judge RUN_DIRECTORY
python run.py alignment-analyze --help

python run.py reward-build --run runs/overreach --out runs/rewards/pairs.jsonl
python run.py reward-score --rm Skywork --pairs runs/rewards/pairs.jsonl --resume
python run.py reward-analyze --pairs runs/rewards/pairs.jsonl
```

Run each alignment checkpoint in its own process. Base-model analyses retain the
original task-attempt validity gate and persona-cluster resampling. The reward
scorer contains the nine-model registry; local reward checkpoints default to
`models/reward` and can be relocated with `RM_ROOT`. Matched-pair controls use
`reward-match`, `reward-verify`, `reward-score-matched`, and
`reward-analyze-matched`; they share the same model loader and scoring functions.

### Selective-memory training

The public training path is the final selective-memory implementation, previously
named `r7_selective_v2`. The earlier `r3`/`r6` training variants are not alternative
entrypoints. The original `r3` retention/capability evaluators remain as named
evaluation modules because they evaluate the final checkpoints.

The bundled final inputs contain **1,456 Qwen3 pairs** and **1,820 OLMo2 pairs**,
with corresponding SFT warmup targets. Their exact recipe lives in
`configs/selective_memory.json`: rank-16 LoRA, SFT followed by DPO. Training code
loads that recipe directly.

```bash
python run.py train sft --base QWEN3_CHECKPOINT --data data/training/warmup_qwen3.jsonl --out runs/qwen3_sft --seed 0
python run.py train dpo --base QWEN3_CHECKPOINT --data data/training/pairs_qwen3.jsonl --init runs/qwen3_sft --out runs/qwen3_dpo --seed 0
python run.py train merge --base QWEN3_CHECKPOINT --adapter runs/qwen3_dpo --out runs/qwen3_merged
```

Use the corresponding `olmo2` files for OLMo2. To regenerate training candidates,
use `prepare-candidates`, `label-candidates`, and `prepare-pairs` in order with a
new `--tag`. The training pool and required-task inputs are included. Candidate
labels and checkpoints are generated artifacts, not bundled model weights.

### Retention and few-shot

```bash
python run.py evaluate-retention --mode gen --base CHECKPOINT --out runs/retention.jsonl
python run.py evaluate-capability --help
python run.py fewshot-generate --model CHECKPOINT --input INPUT_JSONL --out runs/fewshot.jsonl --no-think
```

The retention generator preserves the baseline (no warmth) condition. Historical
Table 6's CIR column uses warmth while its necessary-memory accuracy column uses
baseline. Few-shot results distinguish both conditions; 500 required-task
responses are generated per arm, and accuracy uses the frozen 252 gradable items.
Pairwise preference scores are not factual necessary-memory accuracy.

Few-shot prompts, rubrics, protocols and aggregates are included; the complete
frozen scored-response bundle and scoring runtime are not yet distributed here.
RealPersonaChat currently includes its protocol, attribution and aggregate result,
not an executable reconstruction of the consumer Gemini product.

## Figures

The repository includes the original single-model plotting implementations.
The README displays the paper's original four-model PDF figures; those assets
are distinct from regenerated single-model plots.
