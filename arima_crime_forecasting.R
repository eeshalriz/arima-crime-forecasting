# =============================================================================
# ARIMA Time Series Forecasting
# Dataset: Yearly crime rate (Gotham city — fictional dataset)
# Author:  Eeshal Rizwan
# Course:  F70TS Time Series and Machine Learning — Heriot-Watt University
# =============================================================================
# Methods covered:
#   1. Exploratory time series visualisation
#   2. Variance stabilisation via log transformation
#   3. Stationarity via first-order differencing
#   4. ACF / PACF analysis for model identification
#   5. ARIMA model selection (auto.arima + manual)
#   6. Model comparison via AIC
# =============================================================================

library(tseries)
library(forecast)
library(ggplot2)

# -----------------------------------------------------------------------------
# 1. Load and prepare data
# -----------------------------------------------------------------------------
# Replace the path below with your own CSV file path.
# Expected format: two columns — year (col 1), crime rate (col 2).
data <- read.csv("gotham-crime-rate.csv", stringsAsFactors = FALSE)
head(data)

crime    <- as.numeric(data[[2]])
years    <- seq_len(length(crime))
crime_ts <- ts(crime, start = 1, frequency = 1)

# -----------------------------------------------------------------------------
# 2. Plot original series
# -----------------------------------------------------------------------------
autoplot(crime_ts) +
  ggtitle("Yearly Crime Rate — Original Series") +
  xlab("Year (t = 1, 2, ...)") +
  ylab("Crime rate") +
  theme_minimal()
# Observation: clear upward trend + increasing variance → non-stationary

# -----------------------------------------------------------------------------
# 3. Log transformation to stabilise variance
# -----------------------------------------------------------------------------
log_crime_ts <- log(crime_ts)

autoplot(log_crime_ts) +
  ggtitle("Yearly Crime Rate — Log Transformed") +
  xlab("Year (t = 1, 2, ...)") +
  ylab("log(Crime rate)") +
  theme_minimal()
# Observation: variance is more stable after log transformation

# -----------------------------------------------------------------------------
# 4. First-order differencing to remove trend
# -----------------------------------------------------------------------------
dlog_crime_ts <- diff(log_crime_ts, differences = 1)  # (1 - B) log(X_t)

autoplot(dlog_crime_ts) +
  ggtitle("Yearly Crime Rate — First Difference of Log Series") +
  xlab("Year (t = 2, 3, ...)") +
  ylab("Differenced log(Crime rate)") +
  theme_minimal()
# Observation: trend removed; series fluctuates around a constant mean → weakly stationary

# -----------------------------------------------------------------------------
# 5. ACF and PACF analysis
# -----------------------------------------------------------------------------
# On the differenced log series
acf(as.numeric(dlog_crime_ts),
    lag.max = 20,
    main    = "ACF of (1 - B) log(X_t) — up to 20 lags")

pacf(as.numeric(dlog_crime_ts),
     lag.max = 20,
     main    = "PACF of (1 - B) log(X_t) — up to 20 lags")
# ACF: significant spike at lag 1, then decays → MA or AR component
# PACF: sharp cut-off after lag 1 → suggests AR(1) structure

# On the log-transformed (undifferenced) series for comparison
acf(log_crime_ts,  lag.max = 20, main = "ACF: Log Crime Data (undifferenced)")
pacf(log_crime_ts, lag.max = 20, main = "PACF: Log Crime Data (undifferenced)")

# -----------------------------------------------------------------------------
# 6. ARIMA model selection
# -----------------------------------------------------------------------------
# auto.arima selects optimal ARIMA order by minimising AIC
auto_fit <- auto.arima(
  log_crime_ts,
  d            = 1,          # fix one order of differencing
  seasonal     = FALSE,
  allowmean    = TRUE,
  stepwise     = FALSE,
  approximation = FALSE,
  trace        = FALSE
)

cat("\n--- Auto-selected ARIMA model ---\n")
print(auto_fit)
# Result: ARIMA(1,1,0) with AR(1) = 0.549, AIC = -62.58

# -----------------------------------------------------------------------------
# 7. Fitted model summary
# -----------------------------------------------------------------------------
cat("\n--- Model summary ---\n")
summary(auto_fit)

# Extract estimated coefficients
coef_vals <- coef(auto_fit)
ar_coefs  <- coef_vals[grep("^ar", names(coef_vals))]
ma_coefs  <- coef_vals[grep("^ma", names(coef_vals))]

mu_name <- names(coef_vals)[grepl("mean|intercept", names(coef_vals), ignore.case = TRUE)]
mu_hat  <- if (length(mu_name) > 0) coef_vals[mu_name] else 0

cat("\nEstimated mean of differenced log series (µ̂):", round(mu_hat, 4), "\n")

# Print fitted equation as a string
ar_part <- if (length(ar_coefs) > 0)
  paste0(" - ", paste(round(ar_coefs, 3), "B", collapse = " - ")) else ""
ma_part <- if (length(ma_coefs) > 0)
  paste0(" + ", paste(round(ma_coefs, 3), "B", collapse = " + ")) else ""

cat("\nFitted ARIMA equation:\n")
cat("(1", ar_part, ") · ((1 - B) log(X_t) - µ̂) = (1", ma_part, ") ε_t\n", sep = "")
cat("where ε_t ~ WN(0, σ²)\n\n")

# -----------------------------------------------------------------------------
# 8. Model comparison — ARIMA(1,1,0) vs ARIMA(2,1,1)
# -----------------------------------------------------------------------------
fit_alt <- arima(log_crime_ts, order = c(2, 1, 1), include.mean = TRUE)

cat("--- Model comparison ---\n")
cat(sprintf("ARIMA(1,1,0)  AIC = %.2f\n", AIC(auto_fit)))
cat(sprintf("ARIMA(2,1,1)  AIC = %.2f\n", AIC(fit_alt)))
cat("\nLower AIC is better. ARIMA(1,1,0) is preferred (parsimony principle).\n")
