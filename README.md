# RCSF-AMP

Residue-Confidence-Guided Sequence--Structure Fusion for antimicrobial peptide classification.

RCSF-AMP combines peptide sequence representations with ESMFold-derived residue graphs. Residue-level pLDDT scores regulate the contribution of predicted geometry through a calibrated structural representation before sequence--structure interaction and peptide-level prediction.

## Repository layout

| Path | Purpose |
| --- | --- |
| `reproduction/benchmark2/` | Archived calibrated implementation and five-seed Benchmark 2 configurations |
| `models/` | Legacy model modules and graph utilities |
| `configs/` | Legacy training and evaluation configurations |
| `data_processing/` | Sequence, embedding, and graph preparation utilities |
| `experiments/` | Benchmark, ablation, and intervention runners |
| `scripts/` | Data preparation and result utilities |
| `tests/` | Smoke tests and physical-removal checks |
| `utils/` | Dataset, loss, metric, and checkpoint helpers |
| `docs/` | Reproducibility and data-preparation notes |
| `results/` | Compact metric summaries and protocol manifests |

Raw datasets, generated structures, embedding caches, checkpoints, and training outputs are not part of this repository. Prepare them locally and point the supplied configurations to their paths.

## Environment

The archived Benchmark 2 implementation uses Python 3.10, PyTorch 2.2.1, and PyTorch Geometric 2.6.1. Its requirements include Mamba-SSM for legacy branches, but the reported Benchmark 2 configurations disable Bi-Mamba.

```bash
conda create -n rcsf_amp python=3.10 -y
conda activate rcsf_amp
pip install -r reproduction/benchmark2/code/requirements.txt
```

GPU builds of PyTorch Geometric and Mamba-SSM should match the installed CUDA and PyTorch versions.

## Data preparation

Prepare the benchmark split files, residue graphs, and sequence embeddings locally. Set the data and warm-start checkpoint roots before running the experiments:

```bash
export SUCF_DATA_ROOT=/path/to/prepared_data
export SUCF_WARM_START_ROOT=/path/to/warm_start_checkpoints
```

The variable names are retained for compatibility with the existing experiment scripts. The expected file layout and preprocessing sequence are described in `docs/reproducibility.md`.

## Training

For the reported Benchmark 2 full-model and explicit-gate-off comparison, follow the [Benchmark 2 reproduction guide](docs/reproducibility.md). It points to `reproduction/benchmark2/code/train_sucf.py` and the archived `final_gate_on_seed*.yaml` and `final_gate_off_seed*.yaml` configurations. The root `train_sucf.py`, `configs/training_config.yaml`, and `run_experiments.sh` are legacy entry points and do not reproduce that comparison.

## Results

Compact aggregate tables and protocol notes are stored under `results/`. The reported main comparisons use five local seeds. See `results/README.md` for the file list and metric definitions.

## Scope

This release supports the reported computational AMP classification experiments. It does not include prospective wet-lab validation or raw data redistribution.

## License

MIT License
