"""
Portfolio Cumulants — PDF Section 3

Muzy, Sornette, Delour & Arneodo (2001) "Multifractal returns and
hierarchical portfolio theory" makalesinin Section 3 akisini Streamlit projesine
uygular.

Iki katman birlikte verilir:

1) Empirical / sample cumulants
   - eta_i(t,tau) = ln(P_i(t) / P_i(t-tau))
   - r_i(t,tau) = exp(eta_i(t,tau)) - 1
   - R_tau(t) = sum_i w_i r_i(t,tau)          [PDF eq. 40]
   - R_tau serisinden C1..C6 sample cumulants hesaplanir.

2) PDF Section 3 perturbation cumulants, independent multifractal assets
   - C^P_1..C^P_6 icin PDF eq. 62-67 yaklasimlari uygulanir.
   - Bu kisim Section 3.2'deki bagimsiz varlik varsayimina dayanir.
   - Correlated multivariate characteristic function Section 5'e aittir; burada uygulanmaz.

Notlar:
- tau_days islem gunu cinsindendir; formullerde tau = tau_days / trading_days yil olarak kullanilir.
- sigma^2_i yillik log-return varyansi olarak tahmin edilir.
- lambda^2_i ve T_i, varsa multifraktal kalibrasyon sayfasindan; yoksa varsayilanlardan gelir.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

EPS = 1e-12


@dataclass
class PortfolioCumulants:
    c1: float
    c2: float
    c3: float
    c4: float
    c5: float
    c6: float
    mean: float
    variance: float
    std: float
    skewness: float
    excess_kurtosis: float
    n: int


def as_clean_prices(prices: pd.DataFrame, symbols: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Fiyat matrisini numeric, finite ve ortak tarihli hale getirir."""
    if prices is None or prices.empty:
        return pd.DataFrame()

    clean = prices.copy()

    if symbols:
        existing = [symbol for symbol in symbols if symbol in clean.columns]
        clean = clean[existing]

    clean = clean.apply(pd.to_numeric, errors="coerce")
    clean = clean.replace([np.inf, -np.inf], np.nan)
    clean = clean.dropna(how="all")
    clean = clean.dropna(how="any")
    clean = clean.sort_index()

    return clean


def normalize_weights(weights: Sequence[float], n_assets: Optional[int] = None) -> np.ndarray:
    """Agirlik vektorunu float array'e cevirir ve toplami 1 olacak sekilde normalize eder."""
    arr = np.asarray(weights, dtype=float)

    if n_assets is not None and len(arr) != int(n_assets):
        raise ValueError("Agirlik sayisi hisse sayisi ile ayni olmali.")

    arr[~np.isfinite(arr)] = 0.0
    arr[np.abs(arr) < EPS] = 0.0

    total = float(arr.sum())
    if abs(total) <= EPS:
        raise ValueError("Agirlik toplami sifir olamaz.")

    return arr / total


def calculate_multiscale_log_returns(prices: pd.DataFrame, tau: int) -> pd.DataFrame:
    """eta_i(t,tau)=ln(P_i(t)/P_i(t-tau)) continuous/log return hesaplar."""
    tau = int(tau)
    if tau <= 0:
        raise ValueError("tau pozitif tam sayi olmali")

    if prices is None or prices.empty or len(prices) <= tau:
        return pd.DataFrame(index=getattr(prices, "index", None))

    eta = np.log(prices / prices.shift(tau))
    eta = eta.replace([np.inf, -np.inf], np.nan)
    return eta.dropna(how="all")


def calculate_asset_tau_returns(
    prices: pd.DataFrame,
    tau: int,
    return_mode: str = "discrete",
) -> pd.DataFrame:
    """
    Her hisse icin tau olceginde getiri matrisi hesaplar.

    return_mode:
    - "discrete": r_i(t,tau)=exp(eta_i)-1, PDF Section 3 portfoy return tanimina uygun.
    - "continuous": eta_i(t,tau), kucuk tau yaklasimi ve log-return okumasi icin.
    """
    eta = calculate_multiscale_log_returns(prices, tau)
    if eta.empty:
        return eta

    if return_mode == "continuous":
        returns = eta
    elif return_mode == "discrete":
        returns = np.exp(eta) - 1.0
    else:
        raise ValueError("return_mode 'discrete' veya 'continuous' olmali")

    returns = returns.replace([np.inf, -np.inf], np.nan)
    return returns.dropna(how="all")


def calculate_portfolio_tau_returns(
    prices: pd.DataFrame,
    weights: Sequence[float],
    tau: int,
    symbols: Optional[Sequence[str]] = None,
    return_mode: str = "discrete",
) -> pd.Series:
    """R_tau(t)=sum_i w_i*r_i(t,tau) portfoy return serisini hesaplar."""
    clean_prices = as_clean_prices(prices, symbols)
    if clean_prices.empty:
        return pd.Series(dtype="float64", name=f"R_tau_{tau}")

    clean_symbols = list(clean_prices.columns)
    w = normalize_weights(weights, n_assets=len(clean_symbols))

    asset_returns = calculate_asset_tau_returns(clean_prices, tau=tau, return_mode=return_mode)
    if asset_returns.empty:
        return pd.Series(dtype="float64", name=f"R_tau_{tau}")

    asset_returns = asset_returns[clean_symbols].dropna(how="any")

    if asset_returns.empty:
        return pd.Series(dtype="float64", name=f"R_tau_{tau}")

    portfolio_returns = asset_returns @ w
    portfolio_returns.name = f"R_tau_{tau}"
    return portfolio_returns.replace([np.inf, -np.inf], np.nan).dropna()


def calculate_sample_cumulants(series: Iterable[float]) -> PortfolioCumulants:
    """
    Sample/population cumulant tahmini.

    Merkezi momentlerden hesaplanir:
    C1 = mean
    C2 = m2
    C3 = m3
    C4 = m4 - 3*m2^2
    C5 = m5 - 10*m3*m2
    C6 = m6 - 15*m4*m2 - 10*m3^2 + 30*m2^3

    Bu, PDF eq. 47-52'nin merkezi moment karsiligidir.
    """
    arr = np.asarray(list(series), dtype=float)
    arr = arr[np.isfinite(arr)]
    n = int(len(arr))

    if n == 0:
        return PortfolioCumulants(
            c1=np.nan,
            c2=np.nan,
            c3=np.nan,
            c4=np.nan,
            c5=np.nan,
            c6=np.nan,
            mean=np.nan,
            variance=np.nan,
            std=np.nan,
            skewness=np.nan,
            excess_kurtosis=np.nan,
            n=0,
        )

    mean = float(np.mean(arr))
    centered = arr - mean

    m2 = float(np.mean(centered ** 2))
    m3 = float(np.mean(centered ** 3))
    m4 = float(np.mean(centered ** 4))
    m5 = float(np.mean(centered ** 5))
    m6 = float(np.mean(centered ** 6))

    c1 = mean
    c2 = m2
    c3 = m3
    c4 = m4 - 3.0 * (m2 ** 2)
    c5 = m5 - 10.0 * m3 * m2
    c6 = m6 - 15.0 * m4 * m2 - 10.0 * (m3 ** 2) + 30.0 * (m2 ** 3)

    std = float(np.sqrt(max(c2, 0.0)))
    skewness = float(c3 / (std ** 3)) if std > EPS else np.nan
    excess_kurtosis = float(c4 / (c2 ** 2)) if c2 > EPS else np.nan

    return PortfolioCumulants(
        c1=c1,
        c2=c2,
        c3=c3,
        c4=c4,
        c5=c5,
        c6=c6,
        mean=mean,
        variance=c2,
        std=std,
        skewness=skewness,
        excess_kurtosis=excess_kurtosis,
        n=n,
    )


def calculate_portfolio_sample_cumulants_by_tau(
    prices: pd.DataFrame,
    weights: Sequence[float],
    time_scales: Sequence[int],
    symbols: Optional[Sequence[str]] = None,
    return_mode: str = "discrete",
    trading_days: int = 252,
) -> Tuple[pd.DataFrame, Dict[int, pd.Series]]:
    """Bir portfoy icin farkli tau olceklerinde empirical/sample C1..C6 tablosu uretir."""
    clean_prices = as_clean_prices(prices, symbols)
    if clean_prices.empty:
        return pd.DataFrame(), {}

    clean_symbols = list(clean_prices.columns)
    w = normalize_weights(weights, n_assets=len(clean_symbols))
    valid_taus = sorted({int(tau) for tau in time_scales if int(tau) > 0 and int(tau) < len(clean_prices)})

    rows: List[Dict[str, float]] = []
    return_series_by_tau: Dict[int, pd.Series] = {}

    for tau in valid_taus:
        portfolio_returns = calculate_portfolio_tau_returns(
            prices=clean_prices,
            weights=w,
            tau=tau,
            symbols=clean_symbols,
            return_mode=return_mode,
        )
        return_series_by_tau[tau] = portfolio_returns
        cumulants = calculate_sample_cumulants(portfolio_returns.values)

        annual_factor = float(trading_days) / float(tau)
        annualized_mean = cumulants.c1 * annual_factor if np.isfinite(cumulants.c1) else np.nan
        annualized_vol = cumulants.std * np.sqrt(annual_factor) if np.isfinite(cumulants.std) else np.nan

        rows.append({
            "Tau": tau,
            "Tau (Yıl)": float(tau) / float(trading_days),
            "N": cumulants.n,
            "Empirical C1 / Mean": cumulants.c1,
            "Empirical C1 (%)": cumulants.c1 * 100 if np.isfinite(cumulants.c1) else np.nan,
            "Empirical C2 / Variance": cumulants.c2,
            "Empirical Std": cumulants.std,
            "Empirical Std (%)": cumulants.std * 100 if np.isfinite(cumulants.std) else np.nan,
            "Empirical Annualized Mean (%)": annualized_mean * 100 if np.isfinite(annualized_mean) else np.nan,
            "Empirical Annualized Vol (%)": annualized_vol * 100 if np.isfinite(annualized_vol) else np.nan,
            "Empirical C3": cumulants.c3,
            "Empirical Skewness": cumulants.skewness,
            "Empirical C4": cumulants.c4,
            "Empirical Excess Kurtosis": cumulants.excess_kurtosis,
            "Empirical C5": cumulants.c5,
            "Empirical C6": cumulants.c6,
        })

    return pd.DataFrame(rows), return_series_by_tau


# Geriye donuk uyumluluk icin eski isim korunur.
def calculate_portfolio_cumulants_by_tau(*args, **kwargs):
    return calculate_portfolio_sample_cumulants_by_tau(*args, **kwargs)


def _safe_float(value, default=np.nan) -> float:
    try:
        out = float(value)
        if np.isfinite(out):
            return out
    except Exception:
        pass
    return float(default) if np.isfinite(default) else np.nan


def extract_calibrated_lambda2(
    calibration_data: Optional[Dict[str, object]],
    symbols: Sequence[str],
    default_lambda2: float = 0.02,
    manual_lambda2: Optional[float] = None,
    source: str = "calibration_or_default",
    clip_nonnegative: bool = True,
) -> pd.Series:
    """Multifraktal kalibrasyondan diagonal lambda^2_i serisini ceker."""
    symbols = list(symbols)
    result = pd.Series(default_lambda2, index=symbols, dtype=float)

    if source == "manual" and manual_lambda2 is not None:
        result[:] = float(manual_lambda2)
    elif source in {"calibration", "calibration_or_default"} and calibration_data:
        asset_params = calibration_data.get("asset_params") if isinstance(calibration_data, dict) else None
        if isinstance(asset_params, pd.DataFrame) and not asset_params.empty and "Sembol" in asset_params.columns:
            params = asset_params.set_index("Sembol")
            col = "lambda^2" if "lambda^2" in params.columns else None
            if col:
                for symbol in symbols:
                    if symbol in params.index:
                        value = _safe_float(params.loc[symbol, col], default=np.nan)
                        if np.isfinite(value):
                            result.loc[symbol] = value
    elif source == "default":
        result[:] = float(default_lambda2)

    if clip_nonnegative:
        result = result.clip(lower=0.0)

    return result.astype(float)


def extract_integral_time_days(
    calibration_data: Optional[Dict[str, object]],
    symbols: Sequence[str],
    default_integral_days: float = 252.0,
    manual_integral_days: Optional[float] = None,
    source: str = "magnitude_or_default",
) -> pd.Series:
    """Magnitude covariance T_ij matrisinden diagonal T_i tahmini ceker; yoksa default kullanir."""
    symbols = list(symbols)
    result = pd.Series(default_integral_days, index=symbols, dtype=float)

    if source == "manual" and manual_integral_days is not None:
        result[:] = float(manual_integral_days)
    elif source in {"magnitude", "magnitude_or_default"} and calibration_data:
        t_matrix = calibration_data.get("magnitude_t_matrix") if isinstance(calibration_data, dict) else None
        if isinstance(t_matrix, pd.DataFrame) and not t_matrix.empty:
            for symbol in symbols:
                if symbol in t_matrix.index and symbol in t_matrix.columns:
                    value = _safe_float(t_matrix.loc[symbol, symbol], default=np.nan)
                    if np.isfinite(value) and value > 0:
                        result.loc[symbol] = value
    elif source == "default":
        result[:] = float(default_integral_days)

    result = result.astype(float)
    result[result <= 0] = float(default_integral_days)
    return result


def estimate_annual_log_parameters(
    prices: pd.DataFrame,
    symbols: Sequence[str],
    trading_days: int = 252,
) -> pd.DataFrame:
    """Günlük log getirilerden mu_i ve sigma_i^2 annualized parametrelerini tahmin eder."""
    clean_prices = as_clean_prices(prices, symbols)
    if clean_prices.empty:
        return pd.DataFrame()

    daily_eta = np.log(clean_prices / clean_prices.shift(1)).replace([np.inf, -np.inf], np.nan).dropna(how="any")
    rows: List[Dict[str, float]] = []
    for symbol in clean_prices.columns:
        s = pd.to_numeric(daily_eta[symbol], errors="coerce").dropna()
        if len(s) < 2:
            mu = np.nan
            sigma2 = np.nan
        else:
            mu = float(s.mean() * trading_days)
            sigma2 = float(s.var(ddof=1) * trading_days)
        rows.append({
            "Sembol": symbol,
            "mu_i annual log": mu,
            "sigma_i^2 annual": sigma2,
            "sigma_i annual": float(np.sqrt(sigma2)) if np.isfinite(sigma2) and sigma2 >= 0 else np.nan,
            "Daily Log Obs": int(len(s)),
        })
    return pd.DataFrame(rows)


def build_pdf_section3_asset_parameters(
    prices: pd.DataFrame,
    symbols: Sequence[str],
    trading_days: int = 252,
    calibration_data: Optional[Dict[str, object]] = None,
    lambda_source: str = "calibration_or_default",
    default_lambda2: float = 0.02,
    manual_lambda2: Optional[float] = None,
    t_source: str = "magnitude_or_default",
    default_integral_days: float = 252.0,
    manual_integral_days: Optional[float] = None,
    clip_lambda_nonnegative: bool = True,
) -> pd.DataFrame:
    """PDF eq. 62-67 icin gerekli mu_i, sigma_i^2, lambda_i^2 ve T_i tablosunu kurar."""
    stats = estimate_annual_log_parameters(prices, symbols, trading_days=trading_days)
    if stats.empty:
        return pd.DataFrame()

    symbols_clean = stats["Sembol"].tolist()
    lambda2 = extract_calibrated_lambda2(
        calibration_data=calibration_data,
        symbols=symbols_clean,
        default_lambda2=default_lambda2,
        manual_lambda2=manual_lambda2,
        source=lambda_source,
        clip_nonnegative=clip_lambda_nonnegative,
    )
    t_days = extract_integral_time_days(
        calibration_data=calibration_data,
        symbols=symbols_clean,
        default_integral_days=default_integral_days,
        manual_integral_days=manual_integral_days,
        source=t_source,
    )

    params = stats.copy()
    params["lambda_i^2"] = params["Sembol"].map(lambda2).astype(float)
    params["lambda_i"] = np.sqrt(params["lambda_i^2"].clip(lower=0.0))
    params["T_i (gün)"] = params["Sembol"].map(t_days).astype(float)
    params["T_i (yıl)"] = params["T_i (gün)"] / float(trading_days)
    params["h_i approx = 0.5 + lambda^2"] = 0.5 + params["lambda_i^2"]
    return params


def calculate_pdf_independent_theoretical_cumulants_by_tau(
    weights: Sequence[float],
    asset_params: pd.DataFrame,
    time_scales: Sequence[int],
    trading_days: int = 252,
) -> pd.DataFrame:
    """
    PDF Section 3.2 eq. 62-67 perturbation cumulantlarini hesaplar.

    Varsayim: Section 3 ve 4'teki gibi independent multifractal assets.
    Correlated multivariate model Section 5 kapsamindadir.
    """
    if asset_params is None or asset_params.empty:
        return pd.DataFrame()

    params = asset_params.copy()
    symbols = params["Sembol"].tolist()
    w = normalize_weights(weights, n_assets=len(symbols))

    mu = params["mu_i annual log"].astype(float).values
    sigma2 = params["sigma_i^2 annual"].astype(float).values
    lambda2 = params["lambda_i^2"].astype(float).values
    ti_years = params["T_i (yıl)"].astype(float).values

    sigma2 = np.where(np.isfinite(sigma2) & (sigma2 >= 0), sigma2, np.nan)
    lambda2 = np.where(np.isfinite(lambda2) & (lambda2 >= 0), lambda2, np.nan)
    ti_years = np.where(np.isfinite(ti_years) & (ti_years > 0), ti_years, np.nan)

    rows: List[Dict[str, float]] = []
    valid_taus = sorted({int(tau) for tau in time_scales if int(tau) > 0})

    for tau_days in valid_taus:
        tau_years = float(tau_days) / float(trading_days)
        tau_over_t = tau_years / ti_years
        log_tau_over_t = np.log(tau_over_t)

        # PDF eq. 62-67. sigma2 = sigma_i^2, sigma4 = sigma_i^4 etc.
        c1_terms = w * tau_years * (mu + 0.5 * sigma2)
        c2_terms = (w ** 2) * sigma2 * tau_years
        c3_terms = (w ** 3) * (tau_years ** 2) * (
            3.0 * (sigma2 ** 2) - 18.0 * (sigma2 ** 2) * lambda2 * log_tau_over_t
        )
        c4_terms = (w ** 4) * (
            16.0 * (sigma2 ** 3) * (tau_years ** 3)
            - 12.0 * (sigma2 ** 2) * lambda2 * (tau_years ** 2) * log_tau_over_t
        )
        c5_terms = (w ** 5) * (
            125.0 * (sigma2 ** 4) * (tau_years ** 4)
            - 240.0 * (sigma2 ** 3) * lambda2 * (tau_years ** 3) * log_tau_over_t
        )
        c6_terms = (w ** 6) * (
            1296.0 * (sigma2 ** 5) * (tau_years ** 5)
            + 720.0 * (sigma2 ** 3) * (lambda2 ** 2) * (tau_years ** 3) * (log_tau_over_t ** 2)
        )

        c1 = float(np.nansum(c1_terms))
        c2 = float(np.nansum(c2_terms))
        c3 = float(np.nansum(c3_terms))
        c4 = float(np.nansum(c4_terms))
        c5 = float(np.nansum(c5_terms))
        c6 = float(np.nansum(c6_terms))

        std = float(np.sqrt(c2)) if np.isfinite(c2) and c2 >= 0 else np.nan
        skewness = float(c3 / (std ** 3)) if np.isfinite(std) and std > EPS else np.nan
        excess_kurtosis = float(c4 / (c2 ** 2)) if np.isfinite(c2) and c2 > EPS else np.nan

        rows.append({
            "Tau": tau_days,
            "Tau (Yıl)": tau_years,
            "PDF C1": c1,
            "PDF C1 (%)": c1 * 100 if np.isfinite(c1) else np.nan,
            "PDF C2": c2,
            "PDF Std": std,
            "PDF Std (%)": std * 100 if np.isfinite(std) else np.nan,
            "PDF C3": c3,
            "PDF Skewness": skewness,
            "PDF C4": c4,
            "PDF Excess Kurtosis": excess_kurtosis,
            "PDF C5": c5,
            "PDF C6": c6,
            "Mean ln(tau/T_i)": float(np.nanmean(log_tau_over_t)) if np.isfinite(log_tau_over_t).any() else np.nan,
        })

    return pd.DataFrame(rows)


def build_cumulant_comparison_table(empirical_df: pd.DataFrame, theoretical_df: pd.DataFrame) -> pd.DataFrame:
    """Empirical sample cumulants ile PDF perturbation cumulants'i Tau bazinda yan yana getirir."""
    if empirical_df is None or empirical_df.empty:
        empirical_df = pd.DataFrame(columns=["Tau"])
    if theoretical_df is None or theoretical_df.empty:
        theoretical_df = pd.DataFrame(columns=["Tau"])

    comparison = pd.merge(empirical_df, theoretical_df, on=["Tau", "Tau (Yıl)"], how="outer")

    if "Empirical C4" in comparison.columns and "PDF C4" in comparison.columns:
        comparison["C4 Difference (Emp - PDF)"] = comparison["Empirical C4"] - comparison["PDF C4"]
    if "Empirical Excess Kurtosis" in comparison.columns and "PDF Excess Kurtosis" in comparison.columns:
        comparison["Excess Kurtosis Difference"] = comparison["Empirical Excess Kurtosis"] - comparison["PDF Excess Kurtosis"]

    return comparison.sort_values("Tau").reset_index(drop=True)


def calculate_markowitz_portfolio_metrics(
    weights: Sequence[float],
    expected_returns: pd.Series,
    covariance: pd.DataFrame,
    risk_free_rate: float = 0.0,
) -> Dict[str, float]:
    """Markowitz tarafindaki klasik getiri/volatilite/Sharpe metriklerini hesaplar."""
    symbols = list(covariance.columns)
    mu = expected_returns.reindex(symbols).astype(float).values
    cov = covariance.reindex(index=symbols, columns=symbols).astype(float).values
    w = normalize_weights(weights, n_assets=len(symbols))

    portfolio_return = float(w @ mu)
    portfolio_variance = float(w.T @ cov @ w)
    portfolio_volatility = float(np.sqrt(max(portfolio_variance, 0.0)))
    sharpe = (portfolio_return - risk_free_rate) / portfolio_volatility if portfolio_volatility > EPS else np.nan

    return {
        "markowitz_return": portfolio_return,
        "markowitz_variance": portfolio_variance,
        "markowitz_volatility": portfolio_volatility,
        "markowitz_sharpe": sharpe,
    }


def build_weight_table(symbols: Sequence[str], weights: Sequence[float]) -> pd.DataFrame:
    """Agirlik vektorunu tabloya cevirir."""
    w = normalize_weights(weights, n_assets=len(symbols))
    return pd.DataFrame({
        "Sembol": list(symbols),
        "Ağırlık": w,
        "Ağırlık (%)": w * 100,
    })
