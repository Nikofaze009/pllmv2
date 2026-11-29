+# PLLMv2

A PyTorch implementation of a decoder-only language model with grouped-query
attention, rotary embeddings, SwiGLU, and RMSNorm. The project explores
pretraining, a staged data curriculum, and checkpoint resumption.

## Experiment

The foundation run used a 109,529,856-parameter configuration and processed
999,981,056 tokens according to the training telemetry. The archived
[experiment manifest](foundation_bundle/experiment_manifest.json) records its
architecture and training settings. These figures describe training scale.

## Getting started

```sh
python -m pip install -r requirements.txt
python -m pllmv2.train --help
```

The full training run requires a compatible tokenizer, tokenized corpus shards,
and suitable compute. See the paths in `pllmv2/train.py` and
`pllmv2/data_stream.py` before starting. This repository includes source and
experiment configuration. The original corpus and model weights are separate.
