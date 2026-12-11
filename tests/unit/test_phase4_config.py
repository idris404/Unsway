"""Tests for Phase 4 experiment configuration."""

from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from unsway.data.io import write_manifest
from unsway.data.source import sha256_file
from unsway.steering.config import load_phase4_config, resolve_smoke_artifacts


def test_load_full_and_smoke_phase4_configs() -> None:
    """Both steering configurations encode the frozen causal protocol."""
    full = load_phase4_config("configs/phase4.yaml")
    smoke = load_phase4_config("configs/phase4_smoke.yaml")

    assert full.steering.hook_name == "blocks.5.hook_out"
    assert full.steering.interventions[0].index == 4825
    assert full.steering.interventions[2].match_strength_to == "sae_4825"
    assert smoke.steering.max_examples_per_split == 24


def test_phase4_config_requires_zero_strength(tmp_path: Path) -> None:
    """A baseline dose is mandatory for an interpretable sweep."""
    source = Path("configs/phase4_smoke.yaml").read_text(encoding="utf-8")
    path = tmp_path / "invalid.yaml"
    path.write_text(source.replace("[-1.0, 0.0, 1.0]", "[-1.0, 1.0]"), encoding="utf-8")

    with pytest.raises(ValueError, match="include zero"):
        load_phase4_config(path)


def test_smoke_config_uses_generated_artifacts_and_rejects_mismatch(tmp_path: Path) -> None:
    """Smoke inputs follow the generated SAE while retaining report identity checks."""
    sae_path = tmp_path / "sae.safetensors"
    training_path = tmp_path / "training_report.json"
    feature_path = tmp_path / "feature_report.json"
    save_file({"decoder_weight": torch.eye(3)}, sae_path)
    sae_sha = sha256_file(sae_path)
    write_manifest(training_path, {"artifact": {"sha256": sae_sha}})
    write_manifest(
        feature_path,
        {
            "sae_artifact_sha256": sae_sha,
            "top_features": [{"train": {"feature_index": 2}}],
            "raw_neuron_baseline": {"dimension": 1},
        },
    )
    source = Path("configs/phase4_smoke.yaml").read_text(encoding="utf-8")
    source = source.replace("artifacts/phase3_smoke/sae.safetensors", str(sae_path))
    source = source.replace("artifacts/phase3_smoke/training_report.json", str(training_path))
    source = source.replace("artifacts/phase3_smoke/feature_report.json", str(feature_path))
    path = tmp_path / "smoke.yaml"
    path.write_text(source, encoding="utf-8")

    resolved = resolve_smoke_artifacts(load_phase4_config(path))

    assert resolved.inputs.sae_sha256 == sae_sha
    assert resolved.inputs.training_report_sha256 == sha256_file(training_path)
    assert resolved.inputs.feature_report_sha256 == sha256_file(feature_path)
    assert [item.index for item in resolved.steering.interventions] == [2, 1, None]

    write_manifest(feature_path, {"sae_artifact_sha256": "wrong"})
    with pytest.raises(ValueError, match="does not identify the generated SAE"):
        resolve_smoke_artifacts(load_phase4_config(path))
