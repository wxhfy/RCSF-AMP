import ast
import json
import subprocess
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def test_release_layout():
    required_files = {
        "README.md",
        "requirements.txt",
        "train_sucf.py",
        "configs/training_config.yaml",
        "docs/reproducibility.md",
        "results/README.md",
    }
    required_directories = {
        "configs",
        "data_processing",
        "experiments",
        "models",
        "scripts",
        "tests",
        "utils",
    }

    assert all((ROOT / path).is_file() for path in required_files)
    assert all((ROOT / path).is_dir() for path in required_directories)


def test_no_machine_specific_paths_in_release_sources():
    source_files = list(ROOT.glob("*.py")) + list((ROOT / "scripts").glob("*.py"))
    source_files.extend((ROOT / "reproduction").rglob("*.py"))
    source_files.extend((ROOT / "reproduction").rglob("*.yaml"))
    source_text = "\n".join(path.read_text(encoding="utf-8") for path in source_files)
    assert "/home/20T-1/" not in source_text
    assert "/home/fyh0106/" not in source_text


def test_benchmark2_entry_points_and_locked_configs():
    bundle = ROOT / "reproduction" / "benchmark2"
    for doc in ("README.md", "docs/reproducibility.md"):
        assert "reproduction/benchmark2/code/train_sucf.py" in (ROOT / doc).read_text(
            encoding="utf-8"
        )
    code = bundle / "code"
    trainer = ast.parse((code / "train_sucf.py").read_text(encoding="utf-8"))
    assert any(
        isinstance(node, ast.ImportFrom)
        and node.module == "models.sucf_model"
        and any(alias.name == "create_sucf_model" for alias in node.names)
        for node in ast.walk(trainer)
    )
    for path in code.rglob("*.py"):
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    assert (code / "models" / "sucf_model.py").is_file()

    for seed in (32, 37, 42, 47, 52):
        for variant in ("on", "off"):
            path = bundle / "configs" / f"final_gate_{variant}_seed{seed}.yaml"
            config = yaml.safe_load(path.read_text(encoding="utf-8"))
            assert config["random_seed"] == seed
            architecture = config["model"]["architecture"]
            assert architecture["post_scgc_structure_source"] == "calibrated"
            assert architecture["sequence_anchor_mode"] == "learned_blend"
            assert set(architecture["component_ablation"].split("+")) == {
                "without_sgfn", "without_bimamba", "without_sequence_guidance"
            }
            assert architecture.get("use_plddt_gate", True) is (variant == "on")


def test_benchmark2_materializer(tmp_path, monkeypatch):
    bundle = ROOT / "reproduction" / "benchmark2"
    data = tmp_path / "data"
    warm_start = tmp_path / "checkpoints"
    monkeypatch.setenv("SUCF_DATA_ROOT", data.as_posix())
    monkeypatch.setenv("SUCF_WARM_START_ROOT", warm_start.as_posix())
    rendered = tmp_path / "config.yaml"
    subprocess.run(
        [
            sys.executable,
            str(bundle / "scripts" / "materialize_config.py"),
            str(bundle / "configs" / "final_gate_on_seed32.yaml"),
            str(rendered),
        ],
        check=True,
    )
    payload = rendered.read_text(encoding="utf-8")
    assert "${SUCF_" not in payload
    assert yaml.safe_load(payload)["paths"]["data_root"] == data.as_posix()
    assert f"{warm_start.as_posix()}/seed32/best_model_stage_2.0.pth" in payload

    manifest = json.loads(
        (bundle / "manifests" / "benchmark2_split_manifest.json").read_text(encoding="utf-8")
    )
    assert set(manifest["splits"]) == {"train", "validation", "test"}
    for split in manifest["splits"].values():
        assert split["amp"] + split["non_amp"] == split["total"]
        assert len(split["sha256"]) == 64
