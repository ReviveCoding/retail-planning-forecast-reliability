# Separating demand correction from planning assumptions

Technical report · retail-planning-forecast-reliability

The planning framework forecasts weekly item-store demand and then explains a synthetic plan's deviation from realized revenue. The two tasks use different evidence. Forecast errors come from future observations. Planning gaps also depend on assumptions about promotions, growth, stock and capacity.

## Forecast and variance accounting

The workflow supports M5 files or sample panels and evaluates one- and four-week horizons. Fit the structural model and signed residual on training data, compare the combination with the tabular baseline on validation and refit the selected approach with information available before test. Floor final demand at zero while allowing downward corrections.

Let planned quantity and price be $q_0,p_0$. For changes $d_q,d_p$, the revenue change is exactly $p_0d_q+q_0d_p+d_qd_p$. The interaction prevents assigning the joint change twice. When inventory and capacity proxies receive separate allocations, retain the residual needed to reconcile the total. A reconciled account does not prove a particular driver caused the gap.

## Optional GPU study

| Forecast | Test WAPE | Additional diagnostic |
| --- | ---: | --- |
| Tabular reference | 0.0719307 | Absolute bias 5.1701 |
| Conservative residual | 0.0711335 | High-bias slice magnitude fell from 37.8167 to 36.1642 |
| LSTM residual, weight 0.20 | 0.0717125 | Absolute bias 3.8347 |

The LSTM lowered absolute bias about 25.8% while WAPE improved only about 0.30%. A separate median-quantile policy reduced the high-bias slice's lost-sales proxy by 44.76%. Global validation still selected fixed safety buffers. A subgroup diagnostic cannot replace a policy comparison over the full population.

## Reproduction

Run `make run-all` to refresh the core panels and evaluations. Record the dataset mode and forecast horizon. The optional GPU results use a separate validation record. Synthetic planning overrides, proxy lost sales and event-study associations cannot establish realized revenue gains.

## Source record

- [Project documentation at 77609853f](https://github.com/ReviveCoding/retail-planning-forecast-reliability/blob/77609853ff0866dec39f2d38f52413c5dd040d79/README.md)
- [docs/GPU_SPECIALTY_VALIDATION_SUMMARY.md](https://github.com/ReviveCoding/retail-planning-forecast-reliability/blob/77609853ff0866dec39f2d38f52413c5dd040d79/docs/GPU_SPECIALTY_VALIDATION_SUMMARY.md)
- [docs/methodology.md](https://github.com/ReviveCoding/retail-planning-forecast-reliability/blob/77609853ff0866dec39f2d38f52413c5dd040d79/docs/methodology.md)
- [docs/claims.md](https://github.com/ReviveCoding/retail-planning-forecast-reliability/blob/77609853ff0866dec39f2d38f52413c5dd040d79/docs/claims.md)
