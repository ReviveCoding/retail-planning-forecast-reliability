from __future__ import annotations
import pandas as pd
from src.data.leakage_checks import split_forecast_weeks
from src.specialty.structural_expected_demand import StructuralDemandModel
from src.forecasting.tree_baseline import FEATURE_COLS, fit_tabular_forecast
from src.forecasting.simple_ridge import ridge_fit_predict
from src.forecasting.evaluate_forecasts import regression_metrics


def _wape(df: pd.DataFrame, forecast_col='units_forecast') -> float:
    return regression_metrics(df['target_units'], df[forecast_col])['wape']


def _residual_fit_predict(train: pd.DataFrame, predict_df: pd.DataFrame, structural_model, feature_cols: list[str], random_state: int = 42) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    structural_features = structural_model.feature_cols
    # Only reuse the specification. A model fitted for test also saw validation labels.
    structural_model = StructuralDemandModel(train, structural_features, structural_model.alpha)
    train = train.copy()
    predict_df = predict_df.copy()
    train['expected_demand_path'] = structural_model.predict(train[structural_features]).clip(lower=0)
    predict_df['expected_demand_path'] = structural_model.predict(predict_df[structural_features]).clip(lower=0)
    train['residual_target'] = train['target_units'] - train['expected_demand_path']
    cols = [c for c in feature_cols + ['expected_demand_path'] if c in train.columns]
    residual_prediction = ridge_fit_predict(train, predict_df, cols, target_col='residual_target', alpha=1.0)
    forecast = (predict_df['expected_demand_path'] + residual_prediction).clip(lower=0)
    predict_df['residual_prediction'] = residual_prediction
    predict_df['raw_residual_corrected_forecast'] = forecast
    return pd.Series(forecast, index=predict_df.index), train, predict_df


def residual_corrected_forecast(supervised: pd.DataFrame, structural_model, test_weeks=12, gated: bool = True, cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or {}
    validation_weeks = int(cfg.get('validation_weeks', max(4, test_weeks // 2)))
    random_state = int(cfg.get('random_state', 42))
    train_plus_val, test = split_forecast_weeks(supervised, test_weeks)
    train, val = split_forecast_weeks(train_plus_val, validation_weeks)
    feature_cols = [c for c in FEATURE_COLS if c in supervised.columns]

    val_base = fit_tabular_forecast(train, val)
    val_raw_pred, _, _ = _residual_fit_predict(train, val, structural_model, feature_cols, random_state=random_state)
    val_raw = val.copy()
    val_raw['units_forecast'] = val_raw_pred
    validation_baseline_wape = _wape(val_base)
    validation_raw_wape = _wape(val_raw)
    use_residual = (validation_raw_wape <= validation_baseline_wape) if gated else True

    if use_residual:
        test_pred, _, test_aug = _residual_fit_predict(train_plus_val, test, structural_model, feature_cols, random_state=random_state)
        out = test.copy()
        out['units_forecast'] = test_pred
        out['raw_residual_corrected_forecast'] = test_aug['raw_residual_corrected_forecast'].values
        out['residual_prediction'] = test_aug['residual_prediction'].values
        out['expected_demand_path'] = test_aug['expected_demand_path'].values
        out['selected_forecast_source'] = 'raw_residual_correction_selected_on_validation' if gated else 'raw_residual_correction'
    else:
        out = test.copy()
        out['units_forecast'] = fit_tabular_forecast(train_plus_val, test)['units_forecast']
        out['selected_forecast_source'] = 'tabular_baseline_fallback_selected_on_validation'
    out['model'] = 'gated_business_mechanism_residual_correction' if gated else 'business_mechanism_residual_correction_raw'
    out['gate_dataset'] = 'validation' if gated else 'ungated'
    out['validation_baseline_wape_for_gate'] = validation_baseline_wape
    out['validation_raw_wape_for_gate'] = validation_raw_wape
    out['gate_selected_residual'] = bool(use_residual)
    return out
