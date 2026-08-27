"""
Multifraktal Coklu Hisse Kalibrasyonu

Bu modul, Muzy-Sornette-Delour-Arneodo makalesindeki structure function
mantigini Streamlit projesine uygun ve Excel sablonundaki akisa yakin sekilde
uygular.

Ana fikir:
- eta_i(t, tau) = ln(P_i(t) / P_i(t - tau))
- eta'_i = eta_i - mean(eta_i)
- M_i(q, tau) = E(|eta'_i|^q)
- ln M_i(q, tau) = const + zeta_i(q) ln(tau)
- zeta_i(q) ~= h_i q - 0.5 lambda_i^2 q^2

Coklu hisse icin:
- M_ij(1,1,tau) = E(|eta'_i| |eta'_j|)
- ln M_ij = const + zeta_ij(1,1) ln(tau)
- lambda_ij^2 = zeta_i(1) + zeta_j(1) - zeta_ij(1,1)

Not:
Bu modul kalibrasyon uretir. Negatif/off-diagonal lambda^2 degerlerini otomatik
silmez; gosterir ve uyari icin tabloya koyar. Sonraki portfoy modelinde istersek
kullanim matrisi icin clip uygulanabilir.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

EPS = 1e-12


@dataclass
class RegressionResult:
    slope: float
    intercept: float
    r2: float
    std_error: float
    n: int


@dataclass
class ZetaFitResult:
    h: float
    lambda_squared: float
    lambda_value: float
    quadratic_a: float
    quadratic_b: float
    quadratic_c: float
    r2: float
    n: int
    fit_mode: str


def _as_clean_prices(prices: pd.DataFrame, symbols: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Fiyat verisini numeric, finite ve ortak tarihli hale getirir."""
    if prices is None or prices.empty:
        return pd.DataFrame()

    clean = prices.copy()

    if symbols:
        existing = [s for s in symbols if s in clean.columns]
        clean = clean[existing]

    clean = clean.apply(pd.to_numeric, errors="coerce")
    clean = clean.replace([np.inf, -np.inf], np.nan)
    clean = clean.dropna(how="all")
    clean = clean.dropna(how="any")
    clean = clean.sort_index()

    return clean


def calculate_multiscale_log_returns(prices: pd.DataFrame, tau: int) -> pd.DataFrame:
    """Verilen zaman olcegi icin continuous/log return hesaplar."""
    tau = int(tau)
    if tau <= 0:
        raise ValueError("tau pozitif tam sayi olmali")

    if prices is None or prices.empty or len(prices) <= tau:
        return pd.DataFrame(index=getattr(prices, "index", None))

    log_returns = np.log(prices / prices.shift(tau))
    log_returns = log_returns.replace([np.inf, -np.inf], np.nan)
    return log_returns.dropna(how="all")


def centered_abs_returns(multiscale_returns: pd.DataFrame) -> pd.DataFrame:
    """eta -> eta' -> |eta'| donusumu."""
    centered = multiscale_returns - multiscale_returns.mean(axis=0, skipna=True)
    abs_centered = centered.abs().replace([np.inf, -np.inf], np.nan)
    return abs_centered


def linear_regression(x: Iterable[float], y: Iterable[float]) -> RegressionResult:
    """Basit OLS: y = intercept + slope*x."""
    x_arr = np.asarray(list(x), dtype=float)
    y_arr = np.asarray(list(y), dtype=float)

    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr = x_arr[mask]
    y_arr = y_arr[mask]

    n = int(len(x_arr))
    if n < 2:
        return RegressionResult(np.nan, np.nan, np.nan, np.nan, n)

    x_mean = float(np.mean(x_arr))
    y_mean = float(np.mean(y_arr))
    ss_xx = float(np.sum((x_arr - x_mean) ** 2))

    if ss_xx <= EPS:
        return RegressionResult(np.nan, np.nan, np.nan, np.nan, n)

    slope = float(np.sum((x_arr - x_mean) * (y_arr - y_mean)) / ss_xx)
    intercept = float(y_mean - slope * x_mean)

    y_hat = intercept + slope * x_arr
    residuals = y_arr - y_hat
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y_arr - y_mean) ** 2))
    r2 = float(1 - ss_res / ss_tot) if ss_tot > EPS else np.nan

    if n > 2:
        std_error = float(np.sqrt((ss_res / (n - 2)) / ss_xx))
    else:
        std_error = np.nan

    return RegressionResult(slope, intercept, r2, std_error, n)


def fit_zeta_curve(
    q_values: Iterable[float],
    zeta_values: Iterable[float],
    fit_mode: str = "pdf_constrained",
) -> ZetaFitResult:
    """
    zeta(q) egirisini parabole oturtur.

    fit_mode:
    - "pdf_constrained": zeta(q) = h*q - 0.5*lambda^2*q^2, intercept 0.
    - "excel_free_intercept": zeta(q) = a*q^2 + b*q + c, intercept serbest.
    """
    q = np.asarray(list(q_values), dtype=float)
    zeta = np.asarray(list(zeta_values), dtype=float)
    mask = np.isfinite(q) & np.isfinite(zeta)
    q = q[mask]
    zeta = zeta[mask]
    n = int(len(q))

    if n < 2:
        return ZetaFitResult(np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, n, fit_mode)

    if fit_mode == "excel_free_intercept":
        if n < 3:
            return ZetaFitResult(np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, n, fit_mode)
        a, b, c = np.polyfit(q, zeta, 2)
        zeta_hat = a * q ** 2 + b * q + c
        h = float(b)
        lambda_squared = float(-2 * a)
        quadratic_a = float(a)
        quadratic_b = float(b)
        quadratic_c = float(c)
    else:
        # PDF'e daha yakin olan kisitli fit: intercept yok, katsayilar h ve lambda^2.
        # zeta = [q, -0.5*q^2] @ [h, lambda^2]
        design = np.column_stack([q, -0.5 * q ** 2])
        beta, *_ = np.linalg.lstsq(design, zeta, rcond=None)
        h = float(beta[0])
        lambda_squared = float(beta[1])
        quadratic_a = float(-0.5 * lambda_squared)
        quadratic_b = h
        quadratic_c = 0.0
        zeta_hat = design @ beta

    ss_res = float(np.sum((zeta - zeta_hat) ** 2))
    ss_tot = float(np.sum((zeta - np.mean(zeta)) ** 2))
    r2 = float(1 - ss_res / ss_tot) if ss_tot > EPS else np.nan
    lambda_value = float(np.sqrt(lambda_squared)) if lambda_squared >= 0 else np.nan

    return ZetaFitResult(
        h=h,
        lambda_squared=lambda_squared,
        lambda_value=lambda_value,
        quadratic_a=quadratic_a,
        quadratic_b=quadratic_b,
        quadratic_c=quadratic_c,
        r2=r2,
        n=n,
        fit_mode=fit_mode,
    )


def calculate_univariate_moments(
    prices: pd.DataFrame,
    symbols: Sequence[str],
    time_scales: Sequence[int],
    q_values: Sequence[int],
    min_obs: int = 30,
) -> pd.DataFrame:
    """Her hisse, her tau ve her q icin M_i(q,tau) hesaplar."""
    clean_prices = _as_clean_prices(prices, symbols)
    rows: List[Dict[str, float]] = []

    for tau in sorted({int(t) for t in time_scales if int(t) > 0}):
        returns_tau = calculate_multiscale_log_returns(clean_prices, tau)
        abs_centered = centered_abs_returns(returns_tau)

        for symbol in symbols:
            if symbol not in abs_centered.columns:
                continue
            series = pd.to_numeric(abs_centered[symbol], errors="coerce").dropna()
            series = series[np.isfinite(series)]
            n_obs = int(len(series))

            for q in q_values:
                q_int = int(q)
                if n_obs < min_obs:
                    moment = np.nan
                else:
                    moment = float(np.mean(np.power(series.values, q_int)))
                    if not np.isfinite(moment) or moment <= 0:
                        moment = np.nan

                rows.append({
                    "Sembol": symbol,
                    "Tau": tau,
                    "q": q_int,
                    "N": n_obs,
                    "M(q,tau)": moment,
                    "ln M(q,tau)": float(np.log(moment)) if np.isfinite(moment) and moment > 0 else np.nan,
                    "ln Tau": float(np.log(tau)),
                })

    return pd.DataFrame(rows)


def estimate_univariate_zeta(
    moments_df: pd.DataFrame,
    min_scale_points: int = 3,
) -> pd.DataFrame:
    """ln M(q,tau) ~ ln(tau) regresyonu ile zeta_i(q) hesaplar."""
    if moments_df is None or moments_df.empty:
        return pd.DataFrame()

    rows: List[Dict[str, float]] = []

    grouped = moments_df.dropna(subset=["ln M(q,tau)", "ln Tau"]).groupby(["Sembol", "q"])
    for (symbol, q), group in grouped:
        group = group.sort_values("Tau")
        if len(group) < min_scale_points:
            reg = RegressionResult(np.nan, np.nan, np.nan, np.nan, int(len(group)))
        else:
            reg = linear_regression(group["ln Tau"].values, group["ln M(q,tau)"].values)

        rows.append({
            "Sembol": symbol,
            "q": int(q),
            "zeta(q)": reg.slope,
            "Intercept": reg.intercept,
            "R2": reg.r2,
            "Std Error": reg.std_error,
            "Kullanılan Ölçek": reg.n,
        })

    return pd.DataFrame(rows)


def fit_univariate_parameters(
    zeta_df: pd.DataFrame,
    fit_mode: str = "pdf_constrained",
) -> pd.DataFrame:
    """Her hisse icin h, lambda^2 ve lambda parametrelerini fit eder."""
    if zeta_df is None or zeta_df.empty:
        return pd.DataFrame()

    rows: List[Dict[str, float]] = []

    for symbol, group in zeta_df.groupby("Sembol"):
        valid = group.dropna(subset=["q", "zeta(q)"]).sort_values("q")
        fit = fit_zeta_curve(valid["q"].values, valid["zeta(q)"].values, fit_mode=fit_mode)

        zeta_1_rows = valid[valid["q"] == 1]
        if not zeta_1_rows.empty:
            zeta_1 = float(zeta_1_rows["zeta(q)"].iloc[0])
            zeta_1_r2 = float(zeta_1_rows["R2"].iloc[0]) if np.isfinite(zeta_1_rows["R2"].iloc[0]) else np.nan
        elif np.isfinite(fit.h) and np.isfinite(fit.lambda_squared):
            zeta_1 = float(fit.h - 0.5 * fit.lambda_squared)
            zeta_1_r2 = np.nan
        else:
            zeta_1 = np.nan
            zeta_1_r2 = np.nan

        avg_r2 = float(valid["R2"].mean()) if "R2" in valid and not valid.empty else np.nan
        h_minus_lambda2 = fit.h - fit.lambda_squared if np.isfinite(fit.h) and np.isfinite(fit.lambda_squared) else np.nan

        rows.append({
            "Sembol": symbol,
            "h": fit.h,
            "lambda^2": fit.lambda_squared,
            "lambda": fit.lambda_value,
            "h - lambda^2": h_minus_lambda2,
            "zeta(1)": zeta_1,
            "zeta(1) R2": zeta_1_r2,
            "Curve Fit R2": fit.r2,
            "Ortalama Zeta R2": avg_r2,
            "Quadratic a": fit.quadratic_a,
            "Quadratic b": fit.quadratic_b,
            "Quadratic c": fit.quadratic_c,
            "Fit Modu": fit.fit_mode,
            "Zeta Nokta Sayısı": fit.n,
        })

    return pd.DataFrame(rows)


def calculate_pairwise_joint_moments(
    prices: pd.DataFrame,
    symbols: Sequence[str],
    time_scales: Sequence[int],
    min_obs: int = 30,
) -> pd.DataFrame:
    """Her hisse cifti icin M_ij(1,1,tau)=E(|eta'_i||eta'_j|) hesaplar."""
    clean_prices = _as_clean_prices(prices, symbols)
    rows: List[Dict[str, float]] = []
    pairs = list(combinations(symbols, 2))

    if not pairs:
        return pd.DataFrame()

    for tau in sorted({int(t) for t in time_scales if int(t) > 0}):
        returns_tau = calculate_multiscale_log_returns(clean_prices, tau)
        abs_centered = centered_abs_returns(returns_tau)

        for left_symbol, right_symbol in pairs:
            if left_symbol not in abs_centered.columns or right_symbol not in abs_centered.columns:
                continue

            pair_df = abs_centered[[left_symbol, right_symbol]].dropna(how="any")
            pair_df = pair_df.replace([np.inf, -np.inf], np.nan).dropna(how="any")
            n_obs = int(len(pair_df))

            if n_obs < min_obs:
                joint_moment = np.nan
            else:
                joint_moment = float(np.mean(pair_df[left_symbol].values * pair_df[right_symbol].values))
                if not np.isfinite(joint_moment) or joint_moment <= 0:
                    joint_moment = np.nan

            rows.append({
                "Sembol i": left_symbol,
                "Sembol j": right_symbol,
                "Pair": f"{left_symbol}-{right_symbol}",
                "Tau": tau,
                "N": n_obs,
                "M_ij(1,1,tau)": joint_moment,
                "ln M_ij": float(np.log(joint_moment)) if np.isfinite(joint_moment) and joint_moment > 0 else np.nan,
                "ln Tau": float(np.log(tau)),
            })

    return pd.DataFrame(rows)


def estimate_pairwise_zeta(
    pair_moments_df: pd.DataFrame,
    min_scale_points: int = 3,
) -> pd.DataFrame:
    """ln M_ij(1,1,tau) ~ ln(tau) regresyonu ile zeta_ij(1,1) hesaplar."""
    if pair_moments_df is None or pair_moments_df.empty:
        return pd.DataFrame()

    rows: List[Dict[str, float]] = []
    grouped = pair_moments_df.dropna(subset=["ln M_ij", "ln Tau"]).groupby(["Sembol i", "Sembol j", "Pair"])

    for (left_symbol, right_symbol, pair_name), group in grouped:
        group = group.sort_values("Tau")
        if len(group) < min_scale_points:
            reg = RegressionResult(np.nan, np.nan, np.nan, np.nan, int(len(group)))
        else:
            reg = linear_regression(group["ln Tau"].values, group["ln M_ij"].values)

        rows.append({
            "Sembol i": left_symbol,
            "Sembol j": right_symbol,
            "Pair": pair_name,
            "zeta_ij(1,1)": reg.slope,
            "Intercept": reg.intercept,
            "R2": reg.r2,
            "Std Error": reg.std_error,
            "Kullanılan Ölçek": reg.n,
        })

    return pd.DataFrame(rows)


def build_lambda2_matrix(
    symbols: Sequence[str],
    asset_params_df: pd.DataFrame,
    pair_zeta_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    lambda^2 matrisi kurar.

    Diagonal: tek hisse fitinden gelen lambda_i^2.
    Off-diagonal: lambda_ij^2 = zeta_i(1) + zeta_j(1) - zeta_ij(1,1).
    """
    symbols = list(symbols)
    lambda_matrix = pd.DataFrame(np.nan, index=symbols, columns=symbols, dtype=float)
    r2_matrix = pd.DataFrame(np.nan, index=symbols, columns=symbols, dtype=float)

    if asset_params_df is None or asset_params_df.empty:
        return lambda_matrix, r2_matrix, pd.DataFrame()

    params = asset_params_df.set_index("Sembol")
    zeta1: Dict[str, float] = {}

    for symbol in symbols:
        if symbol not in params.index:
            continue
        lambda_value = params.loc[symbol, "lambda^2"] if "lambda^2" in params.columns else np.nan
        zeta_1 = params.loc[symbol, "zeta(1)"] if "zeta(1)" in params.columns else np.nan
        zeta_1_r2 = params.loc[symbol, "zeta(1) R2"] if "zeta(1) R2" in params.columns else np.nan
        lambda_matrix.loc[symbol, symbol] = float(lambda_value) if np.isfinite(lambda_value) else np.nan
        r2_matrix.loc[symbol, symbol] = float(zeta_1_r2) if np.isfinite(zeta_1_r2) else np.nan
        zeta1[symbol] = float(zeta_1) if np.isfinite(zeta_1) else np.nan

    pair_rows: List[Dict[str, float]] = []

    if pair_zeta_df is not None and not pair_zeta_df.empty:
        for _, row in pair_zeta_df.iterrows():
            i = row.get("Sembol i")
            j = row.get("Sembol j")
            if i not in symbols or j not in symbols:
                continue

            zij = float(row.get("zeta_ij(1,1)", np.nan))
            zi = zeta1.get(i, np.nan)
            zj = zeta1.get(j, np.nan)

            if np.isfinite(zi) and np.isfinite(zj) and np.isfinite(zij):
                lambda_ij = zi + zj - zij
            else:
                lambda_ij = np.nan

            lambda_matrix.loc[i, j] = lambda_ij
            lambda_matrix.loc[j, i] = lambda_ij

            pair_r2 = float(row.get("R2", np.nan)) if np.isfinite(row.get("R2", np.nan)) else np.nan
            r2_matrix.loc[i, j] = pair_r2
            r2_matrix.loc[j, i] = pair_r2

            pair_rows.append({
                "Sembol i": i,
                "Sembol j": j,
                "Pair": row.get("Pair", f"{i}-{j}"),
                "zeta_i(1)": zi,
                "zeta_j(1)": zj,
                "zeta_ij(1,1)": zij,
                "lambda^2_ij": lambda_ij,
                "Pair R2": pair_r2,
                "Kullanılan Ölçek": row.get("Kullanılan Ölçek", np.nan),
                "Durum": "Uygun" if np.isfinite(lambda_ij) and lambda_ij >= 0 else "Dikkat",
            })

    pair_lambda_df = pd.DataFrame(pair_rows)
    return lambda_matrix, r2_matrix, pair_lambda_df


def build_clipped_usage_matrix(
    lambda_matrix: pd.DataFrame,
    lower: float = 0.0,
    upper: Optional[float] = None,
) -> pd.DataFrame:
    """Sonraki portfoy modellerinde kullanmak icin opsiyonel clip matrisi."""
    usage = lambda_matrix.copy().astype(float)
    usage = usage.clip(lower=lower)
    if upper is not None:
        usage = usage.clip(upper=upper)
    return usage



def calculate_tau_return_summary(
    prices: pd.DataFrame,
    symbols: Sequence[str],
    time_scales: Sequence[int],
    min_obs: int = 30,
) -> pd.DataFrame:
    """
    Her hisse ve her tau icin log return serisinin ortalama, varyans ve std sapmasini hesaplar.

    Bu tablo structure function icindeki q=2 degerinin okunabilir karsiligidir:
    M(2,tau)=mean((eta-mean(eta))^2), Std(tau)=sqrt(M(2,tau)).
    """
    clean_prices = _as_clean_prices(prices, symbols)
    rows: List[Dict[str, float]] = []

    for tau in sorted({int(t) for t in time_scales if int(t) > 0}):
        returns_tau = calculate_multiscale_log_returns(clean_prices, tau)
        if returns_tau.empty:
            continue

        for symbol in symbols:
            if symbol not in returns_tau.columns:
                continue

            eta = pd.to_numeric(returns_tau[symbol], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            n_obs = int(len(eta))

            if n_obs < min_obs:
                mean_eta = np.nan
                centered_variance = np.nan
                centered_std = np.nan
                sample_std = np.nan
            else:
                mean_eta = float(eta.mean())
                centered = eta - mean_eta
                centered_variance = float(np.mean(centered.values ** 2))
                centered_std = float(np.sqrt(centered_variance)) if centered_variance >= 0 else np.nan
                sample_std = float(eta.std(ddof=1)) if n_obs > 1 else np.nan

            rows.append({
                "Sembol": symbol,
                "Tau": tau,
                "N": n_obs,
                "Mean eta": mean_eta,
                "M(2,tau) / Varyans": centered_variance,
                "Std Tau": centered_std,
                "Std Tau (%)": centered_std * 100 if np.isfinite(centered_std) else np.nan,
                "Sample Std": sample_std,
                "Sample Std (%)": sample_std * 100 if np.isfinite(sample_std) else np.nan,
            })

    return pd.DataFrame(rows)


def calculate_magnitude_series(
    prices: pd.DataFrame,
    tau: int,
    symbols: Sequence[str],
) -> pd.DataFrame:
    """
    PDF'teki magnitude serisini hesaplar:
    omega_i(t,tau)=ln(|eta_i(t,tau)|).

    eta sifira cok yakinsa log(0) olmasin diye EPS kullanilir.
    """
    clean_prices = _as_clean_prices(prices, symbols)
    returns_tau = calculate_multiscale_log_returns(clean_prices, tau)
    if returns_tau.empty:
        return pd.DataFrame()

    omega = np.log(returns_tau.abs().clip(lower=EPS))
    omega = omega.replace([np.inf, -np.inf], np.nan)
    return omega.dropna(how="all")


def calculate_lagged_magnitude_covariances(
    prices: pd.DataFrame,
    symbols: Sequence[str],
    base_tau: int = 1,
    lags: Optional[Sequence[int]] = None,
    min_obs: int = 30,
) -> pd.DataFrame:
    """
    C_ij(delta)=Cov(omega_i(t+delta,tau), omega_j(t,tau)) degerlerini hesaplar.

    Off-diagonal ciftlerde daha stabil ve simetrik bir matris icin C_ij ve C_ji
    yonlerinin ortalamasi kullanilir. Diagonalda klasik autocovariance hesaplanir.
    """
    clean_prices = _as_clean_prices(prices, symbols)
    clean_symbols = [s for s in symbols if s in clean_prices.columns]
    base_tau = int(base_tau)

    if lags is None:
        candidate_lags = [2, 3, 5, 10, 21, 22, 42, 63, 66, 126, 132, 252, 264, 504]
        lags = [lag for lag in candidate_lags if lag > base_tau and lag < len(clean_prices)]
    else:
        lags = [int(lag) for lag in lags if int(lag) > base_tau and int(lag) < len(clean_prices)]

    omega = calculate_magnitude_series(clean_prices, base_tau, clean_symbols)
    rows: List[Dict[str, float]] = []

    if omega.empty or not lags:
        return pd.DataFrame()

    for i_idx, left_symbol in enumerate(clean_symbols):
        for right_symbol in clean_symbols[i_idx:]:
            if left_symbol not in omega.columns or right_symbol not in omega.columns:
                continue

            for lag in sorted(set(lags)):
                left_future = omega[left_symbol].shift(-lag)
                right_current = omega[right_symbol]
                pair_forward = pd.concat([left_future, right_current], axis=1).dropna(how="any")
                pair_forward.columns = ["future_left", "current_right"]

                cov_forward = np.nan
                if len(pair_forward) >= min_obs:
                    cov_forward = float(pair_forward["future_left"].cov(pair_forward["current_right"]))

                if left_symbol == right_symbol:
                    cov_reverse = cov_forward
                    cov_avg = cov_forward
                    n_obs = int(len(pair_forward))
                else:
                    right_future = omega[right_symbol].shift(-lag)
                    left_current = omega[left_symbol]
                    pair_reverse = pd.concat([right_future, left_current], axis=1).dropna(how="any")
                    pair_reverse.columns = ["future_right", "current_left"]

                    cov_reverse = np.nan
                    if len(pair_reverse) >= min_obs:
                        cov_reverse = float(pair_reverse["future_right"].cov(pair_reverse["current_left"]))

                    valid_covs = [c for c in [cov_forward, cov_reverse] if np.isfinite(c)]
                    cov_avg = float(np.mean(valid_covs)) if valid_covs else np.nan
                    n_obs = int(min(len(pair_forward), len(pair_reverse)))

                rows.append({
                    "Sembol i": left_symbol,
                    "Sembol j": right_symbol,
                    "Pair": f"{left_symbol}-{right_symbol}",
                    "Base Tau": base_tau,
                    "Lag": lag,
                    "ln Lag": float(np.log(lag)),
                    "C_ij": cov_forward,
                    "C_ji": cov_reverse,
                    "C_avg": cov_avg,
                    "N": n_obs,
                })

    return pd.DataFrame(rows)


def estimate_magnitude_lambda_t(
    magnitude_cov_df: pd.DataFrame,
    min_lag_points: int = 3,
) -> pd.DataFrame:
    """
    C_ij(delta)= -lambda^2_ij * ln(delta / T_ij) regresyonunu uygular.

    y = intercept + slope * ln(delta)
    slope = -lambda^2_ij
    intercept = lambda^2_ij * ln(T_ij)
    ln(T_ij)=intercept/lambda^2_ij
    """
    if magnitude_cov_df is None or magnitude_cov_df.empty:
        return pd.DataFrame()

    rows: List[Dict[str, float]] = []
    grouped = magnitude_cov_df.dropna(subset=["C_avg", "ln Lag"]).groupby(["Sembol i", "Sembol j", "Pair"])

    for (left_symbol, right_symbol, pair_name), group in grouped:
        group = group.sort_values("Lag")
        if len(group) < min_lag_points:
            reg = RegressionResult(np.nan, np.nan, np.nan, np.nan, int(len(group)))
        else:
            reg = linear_regression(group["ln Lag"].values, group["C_avg"].values)

        lambda_squared = float(-reg.slope) if np.isfinite(reg.slope) else np.nan

        if np.isfinite(lambda_squared) and lambda_squared > EPS and np.isfinite(reg.intercept):
            ln_t = float(reg.intercept / lambda_squared)
            t_days = float(np.exp(ln_t)) if ln_t < 50 else np.nan
        else:
            ln_t = np.nan
            t_days = np.nan

        rows.append({
            "Sembol i": left_symbol,
            "Sembol j": right_symbol,
            "Pair": pair_name,
            "lambda^2 magnitude": lambda_squared,
            "ln(T_ij)": ln_t,
            "T_ij (gün)": t_days,
            "Slope": reg.slope,
            "Intercept": reg.intercept,
            "R2": reg.r2,
            "Std Error": reg.std_error,
            "Kullanılan Lag": reg.n,
            "Durum": "Uygun" if np.isfinite(lambda_squared) and lambda_squared >= 0 else "Dikkat",
        })

    return pd.DataFrame(rows)


def build_magnitude_matrices(
    symbols: Sequence[str],
    magnitude_params_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Magnitude covariance regresyonundan lambda^2, T_ij ve R2 matrislerini kurar."""
    symbols = list(symbols)
    lambda_matrix = pd.DataFrame(np.nan, index=symbols, columns=symbols, dtype=float)
    t_matrix = pd.DataFrame(np.nan, index=symbols, columns=symbols, dtype=float)
    r2_matrix = pd.DataFrame(np.nan, index=symbols, columns=symbols, dtype=float)

    if magnitude_params_df is None or magnitude_params_df.empty:
        return lambda_matrix, t_matrix, r2_matrix

    for _, row in magnitude_params_df.iterrows():
        i = row.get("Sembol i")
        j = row.get("Sembol j")
        if i not in symbols or j not in symbols:
            continue

        lambda2 = row.get("lambda^2 magnitude", np.nan)
        t_days = row.get("T_ij (gün)", np.nan)
        r2 = row.get("R2", np.nan)

        lambda_matrix.loc[i, j] = lambda2
        lambda_matrix.loc[j, i] = lambda2
        t_matrix.loc[i, j] = t_days
        t_matrix.loc[j, i] = t_days
        r2_matrix.loc[i, j] = r2
        r2_matrix.loc[j, i] = r2

    return lambda_matrix, t_matrix, r2_matrix

def run_multifractal_calibration(
    prices: pd.DataFrame,
    symbols: Sequence[str],
    time_scales: Sequence[int],
    q_values: Sequence[int],
    min_obs: int = 30,
    min_scale_points: int = 3,
    fit_mode: str = "pdf_constrained",
    magnitude_base_tau: int = 1,
    magnitude_lags: Optional[Sequence[int]] = None,
    min_lag_points: int = 3,
) -> Dict[str, object]:
    """Tum kalibrasyon akisini tek fonksiyonda calistirir."""
    clean_prices = _as_clean_prices(prices, symbols)
    clean_symbols = [symbol for symbol in symbols if symbol in clean_prices.columns]

    if clean_prices.empty or len(clean_symbols) == 0:
        raise ValueError("Kalibrasyon icin gecerli fiyat verisi bulunamadi.")

    valid_time_scales = sorted({int(t) for t in time_scales if int(t) > 0 and int(t) < len(clean_prices)})
    if len(valid_time_scales) < min_scale_points:
        raise ValueError("Zeta regresyonu icin yeterli zaman olcegi yok.")

    valid_q_values = sorted({int(q) for q in q_values if int(q) > 0})
    if len(valid_q_values) < 2:
        raise ValueError("Curve fitting icin en az 2 q degeri gerekiyor.")

    moments_df = calculate_univariate_moments(
        prices=clean_prices,
        symbols=clean_symbols,
        time_scales=valid_time_scales,
        q_values=valid_q_values,
        min_obs=min_obs,
    )

    zeta_df = estimate_univariate_zeta(
        moments_df=moments_df,
        min_scale_points=min_scale_points,
    )

    asset_params_df = fit_univariate_parameters(
        zeta_df=zeta_df,
        fit_mode=fit_mode,
    )

    pair_moments_df = calculate_pairwise_joint_moments(
        prices=clean_prices,
        symbols=clean_symbols,
        time_scales=valid_time_scales,
        min_obs=min_obs,
    )

    pair_zeta_df = estimate_pairwise_zeta(
        pair_moments_df=pair_moments_df,
        min_scale_points=min_scale_points,
    )

    lambda_matrix, lambda_r2_matrix, pair_lambda_df = build_lambda2_matrix(
        symbols=clean_symbols,
        asset_params_df=asset_params_df,
        pair_zeta_df=pair_zeta_df,
    )

    usage_lambda_matrix = build_clipped_usage_matrix(lambda_matrix, lower=0.0)

    tau_return_summary_df = calculate_tau_return_summary(
        prices=clean_prices,
        symbols=clean_symbols,
        time_scales=valid_time_scales,
        min_obs=min_obs,
    )

    valid_magnitude_lags = None
    if magnitude_lags is not None:
        valid_magnitude_lags = [
            int(lag)
            for lag in magnitude_lags
            if int(lag) > int(magnitude_base_tau) and int(lag) < len(clean_prices)
        ]

    magnitude_cov_df = calculate_lagged_magnitude_covariances(
        prices=clean_prices,
        symbols=clean_symbols,
        base_tau=int(magnitude_base_tau),
        lags=valid_magnitude_lags,
        min_obs=min_obs,
    )

    magnitude_params_df = estimate_magnitude_lambda_t(
        magnitude_cov_df=magnitude_cov_df,
        min_lag_points=min_lag_points,
    )

    (
        magnitude_lambda_matrix,
        magnitude_t_matrix,
        magnitude_r2_matrix,
    ) = build_magnitude_matrices(
        symbols=clean_symbols,
        magnitude_params_df=magnitude_params_df,
    )

    warnings: List[str] = []
    if pair_lambda_df is not None and not pair_lambda_df.empty:
        negative_count = int((pair_lambda_df["lambda^2_ij"] < 0).sum())
        low_r2_count = int((pair_lambda_df["Pair R2"] < 0.70).sum())
        if negative_count > 0:
            warnings.append(f"{negative_count} hisse ciftinde lambda^2_ij negatif hesaplandi; otomatik silinmedi.")
        if low_r2_count > 0:
            warnings.append(f"{low_r2_count} hisse ciftinde pair regresyon R2 degeri 0.70 altinda.")

    if asset_params_df is not None and not asset_params_df.empty:
        negative_diag = int((asset_params_df["lambda^2"] < 0).sum())
        low_curve_r2 = int((asset_params_df["Curve Fit R2"] < 0.70).sum())
        if negative_diag > 0:
            warnings.append(f"{negative_diag} hissede diagonal lambda^2 negatif hesaplandi; veri/olcek secimi kontrol edilmeli.")
        if low_curve_r2 > 0:
            warnings.append(f"{low_curve_r2} hissede zeta curve fit R2 degeri 0.70 altinda.")

    if magnitude_params_df is not None and not magnitude_params_df.empty:
        negative_mag = int((magnitude_params_df["lambda^2 magnitude"] < 0).sum())
        low_mag_r2 = int((magnitude_params_df["R2"] < 0.70).sum())
        invalid_t = int((~np.isfinite(magnitude_params_df["T_ij (gün)"])).sum())
        if negative_mag > 0:
            warnings.append(f"{negative_mag} magnitude covariance regresyonunda lambda^2 negatif hesaplandi.")
        if low_mag_r2 > 0:
            warnings.append(f"{low_mag_r2} magnitude covariance regresyonunda R2 degeri 0.70 altinda.")
        if invalid_t > 0:
            warnings.append(f"{invalid_t} magnitude covariance regresyonunda T_ij tahmini uretilemedi.")

    settings = {
        "symbols": clean_symbols,
        "time_scales": valid_time_scales,
        "q_values": valid_q_values,
        "min_obs": min_obs,
        "min_scale_points": min_scale_points,
        "fit_mode": fit_mode,
        "price_observations": int(len(clean_prices)),
        "magnitude_base_tau": int(magnitude_base_tau),
        "magnitude_lags": sorted(set(valid_magnitude_lags or [])),
        "min_lag_points": int(min_lag_points),
    }

    methodology_notes = [
        "eta_i(t,tau)=ln(P_i(t)/P_i(t-tau)) continuous/log return kullanildi.",
        "M_i(q,tau)=mean(|eta_i - mean(eta_i)|^q) structure function olarak hesaplandi.",
        "zeta_i(q), ln M_i(q,tau) ile ln(tau) regresyonunun egimi olarak alindi.",
        "Diagonal lambda_i^2, zeta_i(q) parabol fitinden hesaplandi.",
        "Off-diagonal lambda_ij^2, zeta_i(1)+zeta_j(1)-zeta_ij(1,1) formuluyle hesaplandi.",
        "Magnitude covariance bolumunde omega_i(t,tau)=ln(|eta_i(t,tau)|) kullanildi.",
        "C_ij(delta)=Cov(omega_i(t+delta,tau),omega_j(t,tau)) regresyonundan lambda^2_ij ve T_ij tahmin edildi.",
        "Negatif/duyarsiz degerler otomatik kaldirilmadi; raporda uyari olarak gosterilir.",
    ]

    return {
        "settings": settings,
        "methodology_notes": methodology_notes,
        "prices": clean_prices,
        "moments": moments_df,
        "tau_return_summary": tau_return_summary_df,
        "zeta": zeta_df,
        "asset_params": asset_params_df,
        "pair_moments": pair_moments_df,
        "pair_zeta": pair_zeta_df,
        "lambda_matrix": lambda_matrix,
        "lambda_r2_matrix": lambda_r2_matrix,
        "usage_lambda_matrix": usage_lambda_matrix,
        "pair_lambda": pair_lambda_df,
        "magnitude_covariances": magnitude_cov_df,
        "magnitude_params": magnitude_params_df,
        "magnitude_lambda_matrix": magnitude_lambda_matrix,
        "magnitude_t_matrix": magnitude_t_matrix,
        "magnitude_r2_matrix": magnitude_r2_matrix,
        "warnings": warnings,
    }
