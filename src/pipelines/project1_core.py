from __future__ import annotations
import pandas as pd
from src.utils import load_yaml, write_csv, project_path
from src.data.ingest_m5 import ensure_m5_available, load_m5_long
from src.data.build_weekly_panel import build_weekly_panel
from src.data.validate_schema import validate_weekly_schema
from src.data.leakage_checks import split_forecast_weeks
from src.features.lag_rolling_features import make_supervised
from src.features.calendar_price_features import add_calendar_price_features
from src.forecasting.seasonal_naive import forecast_seasonal_naive
from src.forecasting.moving_average import forecast_moving_average
from src.forecasting.tree_baseline import fit_tabular_forecast
from src.forecasting.evaluate_forecasts import summarize_model_metrics
from src.planning.generate_synthetic_plan import generate_synthetic_plan
from src.planning.inventory_capacity_proxy import add_inventory_capacity_impacts
from src.planning.what_if_intervention import simulate_interventions, build_intervention_review_queue
from src.variance_bridge.plan_vs_actual import compute_plan_vs_actual_bridge
from src.variance_bridge.actual_vs_actual import compute_actual_vs_actual_bridge
from src.reporting.forecast_metrics_report import write_forecast_metrics_report
from src.reporting.variance_bridge_report import write_variance_bridge_report


def _forecast_holdout(supervised, horizon, weeks):
    train, holdout = split_forecast_weeks(supervised, weeks)
    forecasts = [
        forecast_seasonal_naive(holdout, horizon),
        forecast_moving_average(holdout, horizon),
        fit_tabular_forecast(train, holdout),
    ]
    return train, pd.concat(forecasts, ignore_index=True)


def run_project1_core() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    data_cfg = load_yaml('configs/data_config.yml')
    forecast_cfg = load_yaml('configs/forecast_config.yml')
    plan_cfg = load_yaml('configs/plan_generation_config.yml')
    raw_dir = ensure_m5_available(project_path(data_cfg['paths']['m5_raw_dir']), data_cfg['sample'])
    long_df = load_m5_long(raw_dir, data_cfg.get('real_data_subset'))
    weekly = build_weekly_panel(long_df)
    schema = validate_weekly_schema(weekly)
    if not schema['valid']:
        raise ValueError(f'Weekly schema validation failed: {schema}')
    write_csv(weekly, project_path('outputs/processed/m5_weekly_panel.csv'))

    all_forecasts = []
    plan_horizon = forecast_cfg['horizons_weeks'][0]
    for horizon in forecast_cfg['horizons_weeks']:
        supervised = make_supervised(weekly, horizon)
        supervised = add_calendar_price_features(supervised)
        development, forecasts = _forecast_holdout(supervised, horizon, forecast_cfg['test_weeks'])
        all_forecasts.append(forecasts)
        if horizon == plan_horizon:
            validation_weeks = forecast_cfg.get('specialty', {}).get('validation_weeks', 4)
            _, validation = _forecast_holdout(development, horizon, validation_weeks)
            validation_metrics = summarize_model_metrics(validation)
            plan_model = validation_metrics.sort_values('wape').iloc[0]['model']
    forecast_df = pd.concat(all_forecasts, ignore_index=True)
    metrics = summarize_model_metrics(forecast_df)
    metrics['selected_for_plan'] = metrics['model'].eq(plan_model) & metrics['forecast_horizon'].eq(plan_horizon)
    metrics = metrics.merge(
        validation_metrics[['model', 'forecast_horizon', 'wape']].rename(columns={'wape': 'plan_validation_wape'}),
        on=['model', 'forecast_horizon'], how='left',
    )
    write_csv(forecast_df, project_path('outputs/forecasts/all_forecasts.csv'))
    write_csv(metrics, project_path('outputs/forecasts/forecast_metrics.csv'))

    selected = forecast_df['model'].eq(plan_model) & forecast_df['forecast_horizon'].eq(plan_horizon)
    plan = generate_synthetic_plan(forecast_df.loc[selected], plan_cfg)
    plan = add_inventory_capacity_impacts(plan)
    write_csv(plan, project_path('outputs/plans/synthetic_plan.csv'))
    plan_bridge = compute_plan_vs_actual_bridge(plan)
    actual_bridge = compute_actual_vs_actual_bridge(plan)
    write_csv(plan_bridge, project_path('outputs/variance_bridge/plan_vs_actual_bridge.csv'))
    write_csv(actual_bridge, project_path('outputs/variance_bridge/actual_vs_actual_bridge.csv'))
    intervention = simulate_interventions(plan)
    review_keys = ['item_id','store_id','week_id','target_week_id','forecast_horizon']
    review_extra = [c for c in ['plan_capacity','plan_price','overstock_proxy_units','lost_sales_proxy_units','actual_units'] if c in plan.columns]
    queue_source = plan_bridge.merge(plan[review_keys + review_extra].drop_duplicates(review_keys), on=review_keys, how='left', suffixes=('', '_plan'))
    review_queue = build_intervention_review_queue(queue_source)
    write_csv(intervention, project_path('outputs/plans/what_if_interventions.csv'))
    write_csv(review_queue, project_path('outputs/plans/intervention_review_queue.csv'))
    write_forecast_metrics_report(metrics)
    write_variance_bridge_report(plan_bridge, actual_bridge)
    return weekly, forecast_df, metrics, plan
