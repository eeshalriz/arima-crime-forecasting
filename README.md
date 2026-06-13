# ARIMA Time Series Forecasting

Identifying and fitting an optimal ARIMA model to a yearly crime rate time series using R.

## Overview

This project applies a full ARIMA modelling pipeline to a non-stationary time series:
- Log transformation to stabilise variance
- First-order differencing to remove trend and achieve stationarity
- ACF/PACF analysis to identify model order
- Automated model selection via `auto.arima` (AIC-based)
- Comparison of competing ARIMA specifications

The best-fitting model was **ARIMA(1,1,0)** with AIC = −62.58, outperforming an ARIMA(2,1,1) alternative (AIC = −58.93), supporting the principle of parsimony in time series modelling.

## Methods

| Step | Technique |
|------|-----------|
| Variance stabilisation | Log transformation |
| Stationarity | First-order differencing |
| Model identification | ACF / PACF plots |
| Model selection | `auto.arima` (AIC minimisation) |
| Model comparison | AIC comparison across ARIMA orders |

## Key Result

**Fitted model:**

(1 − 0.549B) · ((1 − B) log(X_t) − µ̂) = ε_t,   ε_t ~ WN(0, σ²)

- AR(1) coefficient: **0.549**
- AIC: **−62.58**
- ARIMA(1,1,0) preferred over ARIMA(2,1,1) on both AIC and parsimony grounds

## Tech Stack

- **Language:** R
- **Packages:** `forecast`, `tseries`, `ggplot2`

## How to Run

```r
# Install required packages if needed
install.packages(c("forecast", "tseries", "ggplot2"))

# Update the CSV path in the script, then run:
source("arima_crime_forecasting.R")
```

## Files

```
arima_crime_forecasting.R   # Full annotated R script
README.md
```

## Author

**Eeshal Rizwan**  
BSc Statistical Data Science — Heriot-Watt University Dubai  
[linkedin.com/in/eeshalrizwan](https://linkedin.com/in/eeshalrizwan)
