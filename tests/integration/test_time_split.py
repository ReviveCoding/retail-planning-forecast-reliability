import pandas as pd
from src.utils import project_path


def test_forecasts_have_future_target_week():
    df = pd.read_csv(project_path('outputs/forecasts/all_forecasts.csv'))
    assert (df['target_week_id'] > df['week_id']).all()


def test_synthetic_plan_follows_validation_selection():
    metrics = pd.read_csv(project_path('outputs/forecasts/forecast_metrics.csv'))
    plan = pd.read_csv(project_path('outputs/plans/synthetic_plan.csv'))
    selected = metrics.loc[metrics['selected_for_plan']]
    assert len(selected) == 1
    assert selected['plan_validation_wape'].item() == metrics['plan_validation_wape'].min()
    assert plan['forecast_horizon'].eq(selected['forecast_horizon'].item()).all()
    assert plan['model'].eq(selected['model'].item()).all()
