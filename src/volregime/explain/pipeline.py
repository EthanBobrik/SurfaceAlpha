"""
Explain one walk-forward fold of a V6 run, and tabulate what needs no attribution across folds.

Since V6 the forecast is `anchor + correction`:

    anchor      a linear model on HAR terms and implied vol, fitted per fold. Explained
                exactly by its coefficients (anchor_explain.py).
    correction  what the network adds, routed by the known regime. Explained here with
                SHAP on the context features and the regime, gradient saliency on the
                surface, and by replacing each input with its training average.

explain_fold explains the ensemble that produced the saved forecast of ONE fold. The
background and every baseline come from that fold's training window and the explained
rows from its test window. No value from outside those two windows is used (the dataset
itself holds every sample in memory; only the two subsets are ever indexed).

Files written by explain_fold (OUTPUT_FILES):

    summary.json                  fold dates, sample counts, size of anchor and correction, SHAP checks
                                  (SHAP holds the surface and the returns at their training average; the
                                  summary says how close that stand-in is to the real correction)
    anchor_coefficients.csv       the anchor's weights, one row per fallback tier
    anchor_contributions.csv      exact share of each anchor feature in the anchor forecast (test rows)
    gate_table.csv                expert weights by regime, averaged over the members
    correction_by_regime.csv      mean and mean |correction| of the test rows in each regime
    input_block_effect.csv        change in the correction when one input is set to its training average
    shap_values.npy               (n_explained, n_features) SHAP values of the correction
    shap_inputs.npy               (n_explained, n_features) the explained rows: [vol history | market state | regime]
    shap_rows.csv                 date, symbol, regime and forecast pieces of the explained rows
    shap_importance.json          mean |SHAP| per column, and with the regime columns added up
    surface_heatmap.npy           (12, 20) gradient x input of the correction, scaled to 0..1
    surface_channel_saliency.npy  (6, 12, 20) signed mean gradient x input per channel
    patch_importance.npy          (4, 5) the heatmap averaged per ViT patch, scaled to 0..1
    attention_rollout.npy         (4, 5) share of rolled-out attention per patch (sums to 1)
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from ..portfolio.regime_rules import REGIME_INT_TO_NAME
from ..training.ensemble import FoldEnsemble
from .anchor_explain import anchor_coefficients, anchor_contributions, gate_table, richest_fitted_tier
from .shap_tabular import NUM_REGIMES, REGIME_FEATURE_NAMES, SHAPExplainer, context_feature_names
from .vit_attribution import N_PATCH_H, N_PATCH_W, gradient_saliency, rollout_patch_scores

logger = logging.getLogger(__name__)

OUTPUT_FILES = (
    "summary.json",
    "anchor_coefficients.csv", "anchor_contributions.csv", "gate_table.csv",
    "correction_by_regime.csv", "input_block_effect.csv",
    "shap_values.npy", "shap_inputs.npy", "shap_rows.csv", "shap_importance.json",
    "surface_heatmap.npy", "surface_channel_saliency.npy", "patch_importance.npy", "attention_rollout.npy",
)
BLOCKS = ("surface", "returns", "vol_history", "market_state", "regime")


# ── the fold and its inputs ──

@dataclass(frozen=True)
class FoldWindow:
    fold: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    members: int | None = None      # how many members the run trained in this fold, when the summary says


def trained_folds(run_dir: str | Path) -> list[int]:
    """Indices of the folds that have a checkpoint folder under the run, ascending."""
    folders = (Path(run_dir) / "outputs" / "checkpoints").glob("fold_*")
    return sorted(int(p.name.split("_")[1]) for p in folders if p.name.split("_")[1].isdigit())


def fold_window(run_dir: str | Path, fold: int) -> FoldWindow:
    """Training and test dates of a fold, from the summary the walk-forward run saved."""
    path = Path(run_dir) / "outputs" / f"fold_{fold}_summary.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: fold {fold} of this run has not been trained.")
    summary = json.loads(path.read_text())
    return FoldWindow(fold, *(str(summary[key]) for key in ("train_start", "train_end", "test_start", "test_end")),
                      members=len(summary["members"]) if "members" in summary else None)


def load_fold(cfg: dict, run_dir: str | Path, fold: int, device="cpu") -> tuple[FoldWindow, FoldEnsemble]:
    """
    The dates and the loaded ensemble of a fold.

    Refuses a fold with fewer checkpoints than members trained: the average of the rest is
    not the model that produced the saved forecast.
    """
    window = fold_window(run_dir, fold)
    ensemble = FoldEnsemble(cfg, fold_idx=fold, output_dir=str(run_dir), device=device)
    ensemble.load_members()
    if window.members is not None and len(ensemble.members) != window.members:
        raise ValueError(
            f"Fold {fold}: checkpoints found for {len(ensemble.members)} of the {window.members} members the run "
            f"trained ({[p.name for p in ensemble.checkpoint_paths()]}). Restore the missing ones before explaining."
        )
    return window, ensemble


@dataclass
class ModelInputs:
    """The stacked inputs of a set of samples, as the model takes them."""
    surface: np.ndarray        # (N, 6, 12, 20)
    returns: np.ndarray        # (N, L, F)
    vol_history: np.ndarray    # (N, 11)
    market_state: np.ndarray   # (N, M)
    anchors: np.ndarray        # (N, 8)
    regime: np.ndarray         # (N, num_regimes) one-hot: the known regime of the sample date

    def __len__(self) -> int:
        return len(self.regime)

    def rows(self, index) -> "ModelInputs":
        return ModelInputs(*(getattr(self, name)[index] for name in self.__dataclass_fields__))

    def mean_row(self) -> "ModelInputs":
        """One row holding the average of every input (missing values ignored)."""
        return ModelInputs(*(np.nanmean(getattr(self, name), axis=0, keepdims=True).astype(np.float32)
                             for name in self.__dataclass_fields__))


def _one_hot(labels: np.ndarray, num_classes: int = NUM_REGIMES) -> np.ndarray:
    return np.eye(num_classes, dtype=np.float32)[np.clip(labels.astype(int), 0, num_classes - 1)]


def model_inputs(subset) -> ModelInputs:
    """Read the inputs of a SurfaceAlphaDataset (sub)set."""
    return ModelInputs(*(subset.arrays(name) for name in ("surface", "returns", "vol_history", "market_state", "anchors")),
                       regime=_one_hot(subset.arrays("targets")[:, 2]))


def context_fill(model: nn.Module) -> np.ndarray:
    """
    What a missing context value stands for in the model, in raw units: one value per
    column of [vol history | market state] (the members of a fold share their scaler).
    """
    scaler = (list(model.members)[0] if hasattr(model, "members") else model).input_scaler
    return torch.cat([scaler.neutral("vol_history"), scaler.neutral("market_state")]).cpu().numpy()


def explained_inputs(subset, fill: np.ndarray | None = None) -> np.ndarray:
    """
    (N, n_features) rows in the layout shap_tabular explains: [vol history | market state | regime one-hot].

    SHAP needs finite inputs, so missing context values are replaced by `fill` (one value per
    context column, from context_fill). The model reads a missing value as the training mean;
    with that fill the explained function agrees with it. Without `fill` holes become 0.
    """
    inputs = subset if isinstance(subset, ModelInputs) else model_inputs(subset)
    context = np.concatenate([inputs.vol_history, inputs.market_state], axis=1)
    fill = np.zeros(context.shape[1], dtype=np.float32) if fill is None else np.asarray(fill, dtype=np.float32)
    context = np.where(np.isnan(context), fill[None, :], context)
    return np.concatenate([context, inputs.regime], axis=1).astype(np.float32)


def _sample_rows(n_total: int, n: int, seed: int) -> np.ndarray:
    """`n` distinct row numbers in ascending order, or all of them when there are fewer."""
    if n >= n_total:
        return np.arange(n_total)
    return np.sort(np.random.default_rng(seed).choice(n_total, size=n, replace=False))


def _forward(model: nn.Module, inputs: ModelInputs, device, batch_size: int = 256) -> dict[str, np.ndarray]:
    """The model's outputs for every row, without gradients."""
    parts = []
    with torch.no_grad():
        for start in range(0, len(inputs), batch_size):
            batch = inputs.rows(slice(start, start + batch_size))
            t = {name: torch.from_numpy(np.ascontiguousarray(getattr(batch, name))).to(device)
                 for name in batch.__dataclass_fields__}
            parts.append(model(t["surface"], t["returns"], t["vol_history"], t["market_state"],
                               anchors=t["anchors"], regime=t["regime"]))
    return {key: torch.cat([p[key] for p in parts]).cpu().numpy() for key in ("rv_forecast", "rv_anchor", "rv_residual")}


# ── the pieces ──

def block_effects(model: nn.Module, test: ModelInputs, train: ModelInputs, device="cpu") -> pd.DataFrame:
    """
    How much the correction of the test rows moves when ONE input is replaced by its
    training average (the regime: by the training frequencies of the regimes).

    A direct measure of which inputs the network uses, in log-RV units: no attribution
    method is involved. Columns: block, mean_abs_change, max_abs_change.
    """
    reference = train.mean_row()
    base = _forward(model, test, device)["rv_residual"]
    rows = []
    for block in BLOCKS:
        replaced = ModelInputs(**{name: getattr(test, name) for name in test.__dataclass_fields__})
        value = getattr(reference, block)
        setattr(replaced, block, np.broadcast_to(value, (len(test),) + value.shape[1:]))
        change = np.abs(_forward(model, replaced, device)["rv_residual"] - base)
        rows.append({"block": block, "mean_abs_change": float(change.mean()), "max_abs_change": float(change.max())})
    return pd.DataFrame(rows)


def _correction_by_regime(outputs: dict[str, np.ndarray], regime: np.ndarray) -> pd.DataFrame:
    labels = regime.argmax(axis=1)
    rows = []
    for k in range(regime.shape[1]):
        correction = outputs["rv_residual"][labels == k]
        rows.append({
            "regime": REGIME_INT_TO_NAME.get(k, f"regime_{k}"), "n": int(len(correction)),
            "mean_correction": float(correction.mean()) if len(correction) else float("nan"),
            "mean_abs_correction": float(np.abs(correction).mean()) if len(correction) else float("nan"),
        })
    return pd.DataFrame(rows)


def _tensor(values: np.ndarray, device) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(values)).to(device)


def explain_fold(cfg: dict, dataset, run_dir: str | Path, fold: int, out_dir: str | Path, *,
                 n_background: int = 256, n_explain: int = 500, n_surface: int = 256,
                 n_shap_samples: int = 200, seed: int = 0, device="cpu") -> dict:
    """
    Explain the ensemble of one fold and write OUTPUT_FILES to `out_dir`.

    Args:
        cfg:            run config; cfg["model"] must describe the trained model, cfg["data"] the features
        dataset:        SurfaceAlphaDataset of the run
        run_dir:        folder holding outputs/checkpoints and outputs/fold_<k>_summary.json
        n_background:   training rows SHAP integrates over
        n_explain:      test rows explained with SHAP
        n_surface:      test rows used for the surface maps
        n_shap_samples: Monte Carlo draws per explained row
    Returns the summary that is also written to summary.json.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device)
    window, ensemble = load_fold(cfg, run_dir, fold, device)
    model = ensemble.as_module().eval()

    train_set = dataset.get_subset(window.train_start, window.train_end)
    test_set = dataset.get_subset(window.test_start, window.test_end)
    if not len(train_set) or not len(test_set):
        raise ValueError(f"Fold {fold}: no samples in its training or test window ({window}).")
    train, test = model_inputs(train_set), model_inputs(test_set)
    reference = train.mean_row()
    logger.info("Fold %d | %d members | train %s..%s (%d rows) | test %s..%s (%d rows)", fold, len(ensemble.members),
                window.train_start, window.train_end, len(train), window.test_start, window.test_end, len(test))

    # the anchor (identical in every member: it is fitted on the same training rows) and the gate
    anchor = ensemble.members[0].anchor
    anchor_coefficients(anchor).to_csv(out_dir / "anchor_coefficients.csv", index=False)
    contributions = anchor_contributions(anchor, test.anchors, reference=train.anchors)
    contributions.table.to_csv(out_dir / "anchor_contributions.csv", index=False)
    gate_table([m.regime_gate for m in ensemble.members]).to_csv(out_dir / "gate_table.csv")

    # how large the two pieces are on the whole test window
    outputs = _forward(model, test, device)
    _correction_by_regime(outputs, test.regime).to_csv(out_dir / "correction_by_regime.csv", index=False)
    effects = block_effects(model, test, train, device)
    effects.to_csv(out_dir / "input_block_effect.csv", index=False)

    # SHAP of the correction on [vol history | market state | regime], surface and returns at the training average
    background_rows = _sample_rows(len(train), n_background, seed)
    explain_rows = _sample_rows(len(test), n_explain, seed + 1)
    fill = context_fill(model)
    x_test = explained_inputs(test, fill)[explain_rows]
    names = context_feature_names(cfg.get("data", {})) + REGIME_FEATURE_NAMES
    explainer = SHAPExplainer(
        model, explained_inputs(train, fill)[background_rows], _tensor(reference.surface, device),
        _tensor(reference.returns, device), device, output="rv_residual", feature_names=names,
        vol_history_dim=train.vol_history.shape[1], anchors_baseline=_tensor(reference.anchors, device),
    )
    logger.info("Fold %d | SHAP on %d rows against %d background rows...", fold, len(x_test), len(background_rows))
    result = explainer.explain(x_test, n_samples=n_shap_samples, seed=seed)
    with torch.no_grad():
        at_baseline = explainer.wrapper(_tensor(x_test, device)).squeeze(-1).cpu().numpy()
    np.save(out_dir / "shap_values.npy", result.shap_values)
    np.save(out_dir / "shap_inputs.npy", x_test)
    index = test_set.index.iloc[explain_rows]
    pd.DataFrame({
        "date": index["date"].astype(str).to_numpy(), "symbol": index["symbol"].astype(str).to_numpy(),
        "regime": [REGIME_INT_TO_NAME.get(int(k), f"regime_{k}") for k in test.regime[explain_rows].argmax(axis=1)],
        "rv_anchor": outputs["rv_anchor"][explain_rows], "rv_residual": outputs["rv_residual"][explain_rows],
        "rv_forecast": outputs["rv_forecast"][explain_rows], "rv_residual_at_baseline": at_baseline,
    }).to_csv(out_dir / "shap_rows.csv", index=False)
    base_value = float(result.base_values[0])
    actual = outputs["rv_residual"][explain_rows]
    (out_dir / "shap_importance.json").write_text(json.dumps({
        "output": "rv_residual",
        "grouped": explainer.grouped_importance(result),
        "columns": explainer.mean_absolute_importance(result),
    }, indent=2))

    # the surface: gradient x input of the correction, and where the ViT's attention goes
    surface_rows = test.rows(_sample_rows(len(test), n_surface, seed + 2))
    saliency = gradient_saliency(
        model, _tensor(surface_rows.surface, device), _tensor(surface_rows.returns, device),
        _tensor(surface_rows.vol_history, device), _tensor(surface_rows.market_state, device),
        output="rv_residual", anchors=_tensor(surface_rows.anchors, device), regime=_tensor(surface_rows.regime, device),
    )
    rollout = rollout_patch_scores(model, _tensor(surface_rows.surface, device)).mean(axis=0)
    np.save(out_dir / "surface_heatmap.npy", saliency.heatmap)
    np.save(out_dir / "surface_channel_saliency.npy", saliency.channel_saliency)
    np.save(out_dir / "patch_importance.npy", saliency.patch_importance)
    np.save(out_dir / "attention_rollout.npy", (rollout / rollout.sum()).reshape(N_PATCH_H, N_PATCH_W))

    summary = {
        "fold": fold,
        "members": len(ensemble.members),
        "window": {"train_start": window.train_start, "train_end": window.train_end,
                   "test_start": window.test_start, "test_end": window.test_end},
        "background": {"n": int(len(background_rows)),
                       "last_date": str(train_set.index["date"].iloc[background_rows].astype(str).max())},
        "explained": {"n": int(len(explain_rows)), "last_date": str(index["date"].astype(str).max()),
                      "n_surface": int(len(surface_rows))},
        "scale": {
            "n_test_rows": int(len(test)),
            "forecast_sd": float(outputs["rv_forecast"].std()),
            "anchor_sd": float(outputs["rv_anchor"].std()),
            "correction_sd": float(outputs["rv_residual"].std()),
            "correction_mean": float(outputs["rv_residual"].mean()),
            "correction_mean_abs": float(np.abs(outputs["rv_residual"]).mean()),
        },
        "anchor": {"rows_with_every_feature": contributions.n_used, "rows": contributions.n_rows,
                   "level_shift": float(anchor.level_shift)},
        "shap": {
            "output": "rv_residual", "n_samples": int(n_shap_samples), "base_value": base_value,
            # expected gradients add up to (output - background mean) only up to sampling error
            "mean_additivity_gap": float(np.abs(result.shap_values.sum(axis=1) - (at_baseline - base_value)).mean()),
            # the function explained is a stand-in for the correction: say so, and how close it is
            "explains": "the correction with the surface and the returns held at their training average "
                        "(rv_residual_at_baseline in shap_rows.csv), not the correction itself",
            "mean_abs_gap_to_the_correction": float(np.abs(actual - at_baseline).mean()),
            "correlation_with_the_correction": _correlation(actual, at_baseline),
        },
        "input_block_effect": {row["block"]: row["mean_abs_change"] for row in effects.to_dict("records")},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _correlation(a: np.ndarray, b: np.ndarray) -> float | None:
    """Pearson correlation, or None when either side does not vary."""
    if np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


# ── across folds ──

def across_folds(cfg: dict, run_dir: str | Path, device="cpu") -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    The anchor and the gate table of every trained fold.

    Returns:
        anchors: one row per fold: fold, test_start, test_end, tier (the richest fitted one, 0 = full),
                 that tier's weights, intercept, level_shift
        gates:   long form: fold, regime, expert, weight (the members' average)
    """
    run_dir = Path(run_dir)
    folds = trained_folds(run_dir)
    if not folds:
        raise FileNotFoundError(f"No fold checkpoints under {run_dir / 'outputs' / 'checkpoints'}")
    anchor_rows, gate_frames = [], []
    for fold in folds:
        window, ensemble = load_fold(cfg, run_dir, fold, device)
        anchor = ensemble.members[0].anchor
        tier = richest_fitted_tier(anchor)          # the full tier, unless the fold could not fit it
        shown = anchor_coefficients(anchor).iloc[tier].drop(["tier", "features", "usable"])
        anchor_rows.append({"fold": fold, "test_start": window.test_start, "test_end": window.test_end, "tier": tier,
                            **shown.astype(float).to_dict()})
        gates = gate_table([m.regime_gate for m in ensemble.members])
        long = gates.rename_axis("regime").reset_index().melt(id_vars="regime", var_name="expert", value_name="weight")
        long.insert(0, "fold", fold)
        gate_frames.append(long)
    return pd.DataFrame(anchor_rows), pd.concat(gate_frames, ignore_index=True)
