---
tags:
- protein-language-model
- richplm
datasets:
- MichelNivard/RichPLM-UniRef90-2025-03
---

# RichPLM on Anvil

This repository collects the completed models from the [RichPLM UniRef90 experiment](https://github.com/MichelNivard/RichPLM-Pilot#readme). Each training round compares one, five and eight objectives at matched sequence exposure. Sizes are evaluated separately. A directory appears only after that model finishes.

| Directory | Context | Objectives in the subdirectories |
| --- | ---: | --- |
| `100m` | 512 | `1-loss`, `5-loss`, `8-loss` |
| `400m` | 768 | Same comparison |
| `600m` | 1,024 | Optional, subject to compute availability |
| `1b` | 1,024 | Optional, subject to compute availability |

For Speedrun models, `model.json` records `signature.engram_width` and the training backend. The two tables read only amino acids at ±1 and ±1/±2, with a separate mask symbol. Each lookup has width 64 for the 100M and 400M presets and 128 from 600M upward. The preset names refer to the original backbone sizes. The engram adds approximately 15M or 30M parameters, respectively.

The single-loss model predicts masked amino acids. Five losses add 3Di, partial CS219 and two Cα log-distance terms. Eight losses add three Foldcomp angle targets. Both joint recipes assign 20% of the weight to masked amino acids.

Each completed model contains native RichPLM weights in `final.pt`, architecture and provenance in `model.json`, and held-out MLM scores in `validation_curve.json`. The separate frozen-encoder evaluation adds `evaluation.json` when available. These are native PyTorch checkpoints. Use the [download and loading instructions](https://github.com/MichelNivard/RichPLM-Pilot#download-a-model) with a trusted revision. The Hub copies omit optimizer state.

The data come from [RichPLM UniRef90 2025_03](https://huggingface.co/datasets/MichelNivard/RichPLM-UniRef90-2025-03). Each protein contributes at most one context window. The internal validation split excludes exact training sequences but can contain homologs. Scores on this panel do not establish generalization to unrelated proteins.
