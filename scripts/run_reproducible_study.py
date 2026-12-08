"""Deterministic End-to-End Reproducible Quantitative Study Runner."""

from __future__ import annotations

import json
import sys
import tempfile
from datetime import timedelta
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_ROOT / "src"), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from apexquant.core.schemas import HypothesisSpec
from apexquant.features import FeatureRegistry
from apexquant.research import QuantitativeHypothesisRunner
from indian_equity_agent.config import settings
from indian_equity_agent.data_platform import MarketDataPipeline
from indian_equity_agent.market_data.calendar import IST, IndianMarketCalendar
from indian_equity_agent.market_data.mock_live_source import MockMarketDataSource
from indian_equity_agent.models import LogisticRegressionModel, QuantModelRegistry
from indian_equity_agent.research import ExperimentTracker
from indian_equity_agent.storage import AnalyticalDatasetStore, MetadataStore


def run_reproducible_study(config_path: Path, out_dir: Path) -> dict:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_store = MetadataStore(db_path=out_dir / "study_meta.db")
    ana_store = AnalyticalDatasetStore(base_dir=out_dir / "datasets")
    pipe = MarketDataPipeline(
        providers={"mock_synthetic": MockMarketDataSource(seed=int(cfg["seed"]))},
        metadata_store=meta_store,
        analytical_store=ana_store,
    )

    end_dt = IST.localize(IndianMarketCalendar.now_ist().replace(tzinfo=None, hour=15, minute=30, second=0, microsecond=0))
    start_dt = end_dt - timedelta(days=int(cfg["days"]))
    df, prov, qual = pipe.ingest_ohlcv(
        symbol=cfg["symbol"],
        start_date=start_dt,
        end_date=end_dt,
        provider_priority=["mock_synthetic"],
        persist=True,
    )

    reg = FeatureRegistry()
    feat_df = reg.build_feature_matrix(df)
    runner = QuantitativeHypothesisRunner(
        model_registry=QuantModelRegistry(metadata_store=meta_store, artifact_dir=out_dir / "models"),
        experiment_tracker=ExperimentTracker(metadata_store=meta_store),
    )
    fcols = ["ret_1", "ret_5", "ret_20", "realized_vol_20", "drawdown_20"]
    spec = HypothesisSpec(
        research_question=f"Reproducible study for {cfg['symbol']} h={cfg['horizon_bars']}",
        null_hypothesis="OOS ROC-AUC <= 0.50",
        alternative_hypothesis="OOS ROC-AUC > 0.50",
        dataset_definition=prov.dataset_version,
        measurement_period=f"{cfg['days']}d",
        feature_definitions=fcols,
        statistical_method="OLS-HAC + L2 Logistic vs Majority Baseline",
    )
    out = runner.evaluate(
        spec=spec,
        feat_df=feat_df,
        feature_cols=fcols,
        model=LogisticRegressionModel(seed=int(cfg["seed"])),
        horizon_bars=int(cfg["horizon_bars"]),
        dataset_version=prov.dataset_version,
        feature_version=reg.version_hash(),
        seed=int(cfg["seed"]),
    )
    return {
        "experiment_id": out["experiment"].experiment_id,
        "dataset_version": prov.dataset_version,
        "dataset_checksum": prov.checksum_sha256,
        "model_id": out["model_metadata"].model_id,
        "model_sha256": out["model_metadata"].artifact_sha256,
        "metrics": out["model_metadata"].metrics,
        "quality_rows": qual.row_count,
    }


if __name__ == "__main__":
    cfg_file = settings.project_root / "configs" / "research_default.json"
    with tempfile.TemporaryDirectory() as tmp:
        res = run_reproducible_study(cfg_file, Path(tmp))
        print(json.dumps(res, indent=2))
