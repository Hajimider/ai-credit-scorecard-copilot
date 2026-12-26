"""Published model release bundle loader with strict manifest completeness validation."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

from credit.config import assert_no_protected_columns, get_artifacts_dir
from credit.models.challengers import ChallengerModel
from credit.scorecard.model import CreditScorecard

REQUIRED_MANIFEST_VERSIONS: tuple[str, ...] = (
    "input_digest",
    "feature_version",
    "split_version",
    "binning_version",
    "model_version",
    "calibrator_version",
    "policy_version",
    "reason_dict_version",
    "eval_version",
)


@dataclass
class ServingBundle:
    mode: str
    run_id: str
    manifest: dict[str, Any]
    scorecard: CreditScorecard
    lgbm_model: ChallengerModel
    feature_snapshot: dict[int, dict[str, Any]]
    approved_reason_dict: dict[str, dict[str, str]]
    policy_config: dict[str, Any]

    @property
    def feature_version(self) -> str:
        return str(self.manifest["versions"]["feature_version"])

    @property
    def policy_version(self) -> str:
        return str(self.manifest["versions"]["policy_version"])

    @property
    def reason_dict_version(self) -> str:
        return str(self.manifest["versions"]["reason_dict_version"])

    def get_application_features(self, application_id: int) -> dict[str, Any] | None:
        return self.feature_snapshot.get(int(application_id))

    def validate_integrity(self) -> None:
        versions = self.manifest.get("versions", {})
        missing = [k for k in REQUIRED_MANIFEST_VERSIONS if not versions.get(k)]
        if missing:
            raise RuntimeError(f"Incomplete model release manifest; missing required versions: {missing}")
        if not self.feature_snapshot:
            raise RuntimeError("Frozen application feature snapshot is empty")
        # Spot-check snapshot keys for zero target / protected leakage
        sample_row = next(iter(self.feature_snapshot.values()))
        assert_no_protected_columns(sample_row.keys(), allow_key=False)

    @classmethod
    def load_latest(
        cls,
        artifacts_dir: str | Path | None = None,
        mode: str | None = None,
    ) -> ServingBundle:
        art_root = get_artifacts_dir(artifacts_dir)
        resolved_mode = mode or os.environ.get("CREDIT_MODE", "demo")
        latest_path = art_root / resolved_mode / "latest.json"
        if not latest_path.exists():
            raise FileNotFoundError(f"Release pointer missing: {latest_path}")
        latest = json.loads(latest_path.read_text(encoding="utf-8"))
        run_id = latest.get("run_id")
        if not run_id or "/" in str(run_id) or "\\" in str(run_id) or ".." in str(run_id):
            raise ValueError(f"Invalid relative run_id in latest.json: {run_id!r}")
        run_dir = art_root / resolved_mode / str(run_id)
        return cls.load_from_run_dir(run_dir)

    @classmethod
    def load_from_run_dir(cls, run_dir: str | Path) -> ServingBundle:
        rdir = Path(run_dir)
        manifest_path = rdir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Release manifest missing: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        versions = manifest.get("versions", {})
        missing = [k for k in REQUIRED_MANIFEST_VERSIONS if not versions.get(k)]
        if missing:
            raise RuntimeError(f"Refusing to start API: manifest missing required versions {missing}")

        required_files = [
            "scorecard.joblib",
            "lgbm.joblib",
            "feature_snapshot.joblib",
            "approved_reasons.json",
            "policy_config.json",
        ]
        for fname in required_files:
            if not (rdir / fname).exists():
                raise FileNotFoundError(f"Refusing to start API: missing bundle artifact {fname}")

        scorecard: CreditScorecard = joblib.load(rdir / "scorecard.joblib")
        lgbm_model: ChallengerModel = joblib.load(rdir / "lgbm.joblib")
        feature_snapshot: dict[int, dict[str, Any]] = joblib.load(rdir / "feature_snapshot.joblib")
        approved_reason_dict: dict[str, dict[str, str]] = json.loads(
            (rdir / "approved_reasons.json").read_text(encoding="utf-8")
        )
        policy_config: dict[str, Any] = json.loads(
            (rdir / "policy_config.json").read_text(encoding="utf-8")
        )

        bundle = cls(
            mode=str(manifest["mode"]),
            run_id=str(manifest["run_id"]),
            manifest=manifest,
            scorecard=scorecard,
            lgbm_model=lgbm_model,
            feature_snapshot=feature_snapshot,
            approved_reason_dict=approved_reason_dict,
            policy_config=policy_config,
        )
        bundle.validate_integrity()
        return bundle
