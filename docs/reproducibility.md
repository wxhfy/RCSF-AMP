# Benchmark 2 Reproducibility Guide

Use `reproduction/benchmark2/code/train_sucf.py` for the archived calibrated RCSF-AMP full-model and explicit-gate-off comparison. The root `train_sucf.py` and `configs/training_config.yaml` are legacy and must not be used for this comparison.

## Benchmark partitions

The reported comparisons use fixed, processed local graph partitions, not a new random split for each seed. The same `train.txt`, `val.txt`, and `test.txt` membership files are reused across seeds within each benchmark. Benchmark 1 counts were checked against graph IDs in the membership lists. For Benchmark 2, list lengths were counted directly and class counts come from the processed-split manifest.

| Benchmark | Partition | Membership file | AMP | Non-AMP | Total |
| --- | --- | --- | ---: | ---: | ---: |
| 1 | Training | `train.txt` | 712 | 712 | 1424 |
| 1 | Validation | `val.txt` | 354 | 354 | 708 |
| 1 | Test | `test.txt` | 712 | 712 | 1424 |
| 2 | Training | `train.txt` | 2877 | 2597 | 5474 |
| 2 | Validation | `val.txt` | 892 | 301 | 1193 |
| 2 | Test | `test.txt` | 894 | 656 | 1550 |

Benchmark 1 membership SHA-256, in training, validation, and test order:

```text
a98200cb362f683ec4605ae5d7f3df63c23c0ce843536f848dc5ca54289bf65a  train.txt
1486756fb743840ffbb273765877c9d9dac42661a41dd15c023923b9ef016bf4  val.txt
4efa6bf5cb6037be95e8cb969f1d7dd11be52dd62ba88919444f21271453f98d  test.txt
```

Benchmark 2 membership SHA-256 values are in the [processed-split manifest](../reproduction/benchmark2/manifests/benchmark2_split_manifest.json). The archived source-count comparison lists published AMP/non-AMP counts of 2878/2600, 895/656, and 894/301 for training, validation, and test, respectively. These are not the membership counts used by the archived runs. The original source membership files were unavailable for per-sample reconciliation, so the cause of the discrepancy and the timing of deduplication relative to partitioning are unverified. A separate Benchmark 2 identity-70 comparison used a different partition; it does not establish a 70% cross-partition identity bound for the main splits above.

## 1. Prepare local inputs

Create local directories for the prepared benchmark splits, ESM-2 and ProtBERT embeddings, and ESMFold residue graphs. Do not commit these generated files to the repository.

Place the processed local Benchmark 2 `train.txt`, `val.txt`, and `test.txt` files next to `graphs/` and `embeddings/` under `SUCF_DATA_ROOT`. The expected split hashes are in `reproduction/benchmark2/manifests/benchmark2_split_manifest.json`. Graph files must retain residue order and normalized pLDDT; the expected embedding subdirectories are `embeddings/amp_embedding` and `embeddings/protbert_embedding`.

## 2. Configure paths

Set `SUCF_DATA_ROOT` and `SUCF_WARM_START_ROOT` to absolute paths. The latter must contain the matched sequence-only checkpoint at `seed{seed}/best_model_stage_2.0.pth` for each seed (`32`, `37`, `42`, `47`, `52`). The checkpoints are not distributed with the repository. Install the dependencies listed in `reproduction/benchmark2/code/requirements.txt`.

## 3. Run the model

From the repository root, materialize the archived template and run it in a separate output directory for each variant and seed:

```bash
repo_root="$PWD"
bundle="$repo_root/reproduction/benchmark2"
variant=on
seed=32
run_dir="$repo_root/outputs/benchmark2/gate_${variant}/seed${seed}"
mkdir -p "$run_dir"
python "$bundle/scripts/materialize_config.py" \
  "$bundle/configs/final_gate_${variant}_seed${seed}.yaml" \
  "$run_dir/config.yaml"
(cd "$run_dir" && python "$bundle/code/train_sucf.py" --config config.yaml --device cuda:0)
```

Use `variant=off` for the matched gate-off control. Both variants use the same downstream fusion and learned sequence reference. The full model uses the calibrated structural representation in the final cross-attention and concatenation; the gate-off configuration disables the explicit SCGC operation while retaining graph-node pLDDT. Neither configuration enables Bi-Mamba, SGFN, or sequence guidance.

## 4. Run controls

Select the final checkpoint by validation AUPR and evaluate at the fixed `0.5` test threshold. The sequence-only checkpoint used to initialize fine-tuning was selected separately by validation MCC. Compare the resulting `test_metrics` with `results/strict_gate_statistics.json`. The configurations are linked to the archived result records, but the exact historical trainer commit was not recorded. This guide does not claim to reproduce the older experiments in `experiments/reproduction_20260804/`.

## 5. Record outputs

Keep large predictions, checkpoints, caches, and logs in local `outputs/` or `runs/` directories. Only compact aggregate tables, split manifests, and protocol descriptions belong in `results/`.
