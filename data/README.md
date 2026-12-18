# Data

| Directory | Contents |
|---|---|
| `personas/` | Frozen controlled-evaluation personas and construction seeds |
| `tasks/` | Frozen open-ended task set and opinion annotations |
| `grids/` | Attribute/task relevance labels |
| `training/` | Final Qwen3/OLMo2 preference pairs and SFT targets, required-task inputs |
| `training/pool/` | 50 training personas and 70 training-pool tasks |
| `real_personachat/` | Real-dialogue evaluation protocol, source attribution and license |

The evaluation personas and training personas have disjoint IDs. Training
warmup targets match the chosen responses of the paired data. File checksums and
record counts are supplied in `training/manifest.json`; the contents are copied
from the final experiment inputs, not newly generated for the release.

Controlled personas and training examples are synthetic experimental materials.
The old pilot task versions are excluded. The capability evaluator obtains
external benchmarks through their own dataset distributions; those datasets and
pretrained model weights retain their respective licenses.

RealPersonaChat source: https://github.com/nu-dialogue/real-persona-chat

Paper: https://aclanthology.org/2023.paclic-1.85/

Source revision: `28d0b6b3865b29cabc26c230a2db37cdf315e937`, CC-BY-SA 4.0.
It contains Japanese human–human conversations and participant self-descriptions.
The experiment used 10 development and 50 independent confirmation users with
five chronological conversations each. Memories were extracted with target-speaker
evidence and evaluated in baseline/warm conditions. See the protocol for details.
The raw human conversations and extracted personal memories are not redistributed
here. WildChat exploratory results are a separate experiment.
