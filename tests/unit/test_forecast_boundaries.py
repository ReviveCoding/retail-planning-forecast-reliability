import numpy as np
import pandas as pd
import pytest

from src.data.ingest_m5 import load_m5_long
from src.data.leakage_checks import check_time_split, split_forecast_weeks
from src.features.lag_rolling_features import make_supervised
from src.forecasting.tree_baseline import train_tree_forecast
from src.specialty.residual_bias_correction import _residual_fit_predict, residual_corrected_forecast
from src.specialty.structural_expected_demand import StructuralDemandModel, fit_structural_expected_demand


def _supervised(horizon):
    # The series spans two M5 calendar years with non-contiguous week identifiers.
    weeks = list(range(11521, 11553)) + list(range(11601, 11609))
    weekly = pd.DataFrame({
        'item_id': 'a', 'store_id': 's', 'week_id': weeks,
        'price_actual': 1.0, 'units_actual': np.arange(len(weeks), dtype=float) % 7,
    })
    return make_supervised(weekly, horizon)


def test_calendar_rollover_and_delayed_labels_are_handled_together():
    data = _supervised(4)
    assert data.loc[data['week_id'].eq(11552), 'target_week_id'].item() == 11604
    development, test = split_forecast_weeks(data, 6)
    train, val = split_forecast_weeks(development, 4)
    assert test['week_id'].tolist() == [11551, 11552, 11601, 11602, 11603, 11604]
    assert train['target_week_id'].max() < val['week_id'].min()
    assert val['target_week_id'].max() < test['week_id'].min()
    assert not check_time_split(data[data['week_id'] < 11551], test)['valid']
    with pytest.raises(ValueError, match='purging'):
        split_forecast_weeks(data.iloc[:6], 2)


@pytest.mark.parametrize('horizon', [1, 4])
def test_unavailable_labels_cannot_change_forecasts_or_the_gate(horizon):
    def predictions(data):
        base = train_tree_forecast(data, test_weeks=6)
        structural, test = fit_structural_expected_demand(data, test_weeks=6)
        gated = residual_corrected_forecast(data, structural, test_weeks=6, cfg={'validation_weeks': 4})
        return pd.DataFrame({
            'baseline': base['units_forecast'],
            'structural': test['expected_demand_path'],
            'gated': gated['units_forecast'],
            'gate_wape': gated['validation_raw_wape_for_gate'],
            'selected': gated['gate_selected_residual'],
        })

    data = _supervised(horizon)
    original = predictions(data)
    _, test = split_forecast_weeks(data, 6)
    data.loc[data['target_week_id'] >= test['week_id'].min(), 'target_units'] += 10000
    pd.testing.assert_frame_equal(predictions(data), original)


def test_validation_residuals_do_not_reuse_structural_fit_on_validation_labels():
    development, _ = split_forecast_weeks(_supervised(1), 6)
    train, val = split_forecast_weeks(development, 4)
    development.loc[val.index, 'target_units'] = 1_000_000
    model = StructuralDemandModel(development, ['price_actual'])
    _, _, predicted = _residual_fit_predict(train, val, model, ['lag_1'])
    # Constant structural feature means the training-only estimate is the training mean.
    np.testing.assert_allclose(predicted['expected_demand_path'], train['target_units'].mean())


def test_residuals_can_lower_demand_and_final_forecasts_remain_nonnegative():
    train = pd.DataFrame({'price_actual': 1.0, 'lag_1': [2, 4, 6], 'target_units': [0, 4, 8]})
    future = pd.DataFrame({'price_actual': 1.0, 'lag_1': [0, 2, 6]})
    model = StructuralDemandModel(train, ['price_actual'])
    prediction, _, detail = _residual_fit_predict(train, future, model, ['lag_1'])
    assert detail['residual_prediction'].iloc[1] < 0 < detail['residual_prediction'].iloc[2]
    assert prediction.iloc[0] == 0
    assert 0 < prediction.iloc[1] < detail['expected_demand_path'].iloc[1]


def test_prices_do_not_backfill_from_a_later_week(tmp_path):
    pd.DataFrame([{
        'id': 'a_s', 'item_id': 'a', 'dept_id': 'd', 'cat_id': 'c',
        'store_id': 's', 'state_id': 'CA', 'd_3': 1, 'd_1': 0, 'd_2': 1,
    }]).to_csv(tmp_path / 'sales_train_validation.csv', index=False)
    pd.DataFrame({
        'd': ['d_1', 'd_2', 'd_3'], 'date': pd.date_range('2026-01-01', periods=3, freq='7D'),
        'wm_yr_wk': [1, 2, 3], 'event_name_1': '', 'weekday': 'Thursday', 'month': 1,
    }).to_csv(tmp_path / 'calendar.csv', index=False)
    pd.DataFrame([{'store_id': 's', 'item_id': 'a', 'wm_yr_wk': 2, 'sell_price': 7.0}]).to_csv(
        tmp_path / 'sell_prices.csv', index=False
    )
    data = load_m5_long(tmp_path)
    assert data['wm_yr_wk'].tolist() == [2, 3]
    assert data['sell_price'].tolist() == [7.0, 7.0]
