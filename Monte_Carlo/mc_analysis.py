"""Experiment wrappers and plotting helpers for :mod:`mc_pricing`.

This module keeps repetitive notebook workflows outside the analysis notebook.
It can create a complete Monte Carlo pricer, study convergence across simulation
sizes, scan one model parameter, and plot selected scan results.

Examples
--------
Create a pricer and inspect all supported prices::

    from mc_analysis import make_pricer

    pricer = make_pricer(
        S0=100,
        K=100,
        r=0.05,
        sigma=0.20,
        T=1.0,
        n_simulations=10_000,
        observation_frequency=12,
        seed=42,
    )
    prices = pricer.all_prices()

Run a small convergence study::

    from mc_analysis import convergence_table

    convergence = convergence_table(
        n_simulations=[1_000, 5_000, 10_000],
        frequencies=[252, 12],
        n_repetitions=10,
    )

Scan volatility and plot selected call prices::

    import numpy as np
    from mc_analysis import parameter_scan, plot_scan

    scan = parameter_scan(
        parameter="sigma",
        values=np.arange(0.10, 0.51, 0.05),
        n_simulations=5_000,
        frequencies=(252, 12),
    )
    plot_scan(
        scan,
        options=["vanilla_call", "asian_arithmetic_fixed_call"],
        title="Call prices versus volatility",
    )
"""
from __future__ import annotations

from collections.abc import Iterable
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from mc_pricing import GBMPathGenerator, MonteCarloOptionPricing


def make_pricer(
    *,
    S0: float = 100,
    K: float = 100,
    r: float = 0.05,
    sigma: float = 0.20,
    T: float = 1,
    n_simulations: int = 10_000,
    steps_per_year: int = 252,
    observation_frequency: int = 252,
    scheme: str = "euler",
    seed: int | None = 42,
    shocks: np.ndarray | None = None,
) -> MonteCarloOptionPricing:
    """Generate paths and construct a Monte Carlo option-pricing object.

    Parameters
    ----------
    S0 : float, default 100
        Initial underlying price.
    K : float, default 100
        Option strike price.
    r : float, default 0.05
        Continuously compounded annual risk-free rate.
    sigma : float, default 0.20
        Annualized volatility.
    T : float, default 1
        Time to expiry in years.
    n_simulations : int, default 10_000
        Number of Monte Carlo paths.
    steps_per_year : int, default 252
        Number of simulation intervals per year.
    observation_frequency : int, default 252
        Number of observations per year used for path-dependent payoffs.
    scheme : {"euler", "milstein", "exact"}, default "euler"
        GBM path-generation method.
    seed : int, optional, default 42
        Random-number seed used when ``shocks`` is not supplied.
    shocks : numpy.ndarray, optional
        Pre-generated standard-normal shocks with shape
        ``(round(T * steps_per_year), n_simulations)``.

    Returns
    -------
    MonteCarloOptionPricing
        Configured pricer containing the newly generated paths.
    """
    generator = GBMPathGenerator(
        S0=S0, rate=r, sigma=sigma, dte=T, nsim=n_simulations,
        timesteps=steps_per_year, scheme=scheme, seed=seed,
    )
    paths = generator.simulate(shocks=shocks)
    return MonteCarloOptionPricing(
        S0=S0, strike=K, rate=r, sigma=sigma, dte=T,
        nsim=n_simulations, timesteps=steps_per_year,
        frequency=observation_frequency, EMpaths=paths,
    )


def convergence_table(
    n_simulations: Iterable[int],
    frequencies: Iterable[int] = (252, 50, 12, 4),
    *,
    n_repetitions: int = 20,
    S0: float = 100,
    K: float = 100,
    r: float = 0.05,
    sigma: float = 0.20,
    T: float = 1,
    steps_per_year: int = 252,
    scheme: str = "euler",
    seed: int = 42,
) -> pd.DataFrame:
    """Estimate Monte Carlo convergence across path counts and frequencies.

    For every simulation count and observation frequency, the function repeats
    the complete simulation ``n_repetitions`` times and summarizes every option
    estimate produced by :meth:`MonteCarloOptionPricing.all_prices`.

    Parameters
    ----------
    n_simulations : iterable of int
        Monte Carlo path counts to evaluate.
    frequencies : iterable of int, default (252, 50, 12, 4)
        Observation frequencies per year for Asian and lookback payoffs.
    n_repetitions : int, default 20
        Independent Monte Carlo repetitions per configuration.
    S0, K, r, sigma, T : float
        Market and contract inputs passed to :func:`make_pricer`.
    steps_per_year : int, default 252
        Simulation intervals per year.
    scheme : {"euler", "milstein", "exact"}, default "euler"
        Path-generation method.
    seed : int, default 42
        Base seed. Repetition ``rep`` uses ``seed + rep``.

    Returns
    -------
    pandas.DataFrame
        Long-form table with columns ``n_simulations``, ``frequency``,
        ``option``, ``mean``, and ``std``.

    Notes
    -----
    The reported standard deviation is the sample standard deviation across
    repetitions, not the within-path payoff standard deviation.
    """
    rows = []
    for n_sim in n_simulations:
        for frequency in frequencies:
            estimates: dict[str, list[float]] = {}
            for rep in range(n_repetitions):
                pricer = make_pricer(
                    S0=S0, K=K, r=r, sigma=sigma, T=T,
                    n_simulations=n_sim, steps_per_year=steps_per_year,
                    observation_frequency=frequency, scheme=scheme,
                    seed=seed + rep,
                )
                for name, value in pricer.all_prices().items():
                    estimates.setdefault(name, []).append(value)
            for option, values in estimates.items():
                rows.append({
                    "n_simulations": n_sim,
                    "frequency": frequency,
                    "option": option,
                    "mean": np.mean(values),
                    "std": np.std(values, ddof=1) if len(values) > 1 else 0.0,
                })
    return pd.DataFrame(rows)


def parameter_scan(
    parameter: str,
    values: Iterable[float],
    *,
    S0: float = 100,
    K: float = 100,
    r: float = 0.05,
    sigma: float = 0.20,
    T: float = 1,
    n_simulations: int = 10_000,
    steps_per_year: int = 252,
    frequencies: tuple[int, ...] = (252, 12),
    scheme: str = "euler",
    seed: int = 2024,
) -> pd.DataFrame:
    """Scan one model parameter using common random numbers.

    Parameters
    ----------
    parameter : {"S0", "K", "r", "sigma", "T"}
        Model input varied across the scan.
    values : iterable of float
        Values assigned to ``parameter``.
    S0, K, r, sigma, T : float
        Baseline model inputs. The selected ``parameter`` is overwritten.
    n_simulations : int, default 10_000
        Number of paths per scan point.
    steps_per_year : int, default 252
        Simulation intervals per year.
    frequencies : tuple of int, default (252, 12)
        Observation frequencies evaluated at each parameter value.
    scheme : {"euler", "milstein", "exact"}, default "euler"
        Path-generation method.
    seed : int, default 2024
        Seed used to generate the shared standard-normal shock matrix.

    Returns
    -------
    pandas.DataFrame
        Long-form table with columns ``parameter``, ``value``, ``frequency``,
        ``option``, and ``price``.

    Raises
    ------
    ValueError
        If ``parameter`` is not one of the supported model inputs.

    Notes
    -----
    The same random innovations are reused across parameter values. This common-
    random-number design reduces noise when comparing neighboring scan points.
    """
    if parameter not in {"S0", "K", "r", "sigma", "T"}:
        raise ValueError("parameter must be one of S0, K, r, sigma, T")

    values = list(values)
    max_steps = max(int(round((v if parameter == "T" else T) * steps_per_year)) for v in values)
    rng = np.random.default_rng(seed)
    common_shocks = rng.standard_normal((max_steps, n_simulations))

    rows = []
    for value in values:
        params = dict(S0=S0, K=K, r=r, sigma=sigma, T=T)
        params[parameter] = value
        n_steps = int(round(params["T"] * steps_per_year))
        shocks = common_shocks[:n_steps]
        for frequency in frequencies:
            pricer = make_pricer(
                **params, n_simulations=n_simulations,
                steps_per_year=steps_per_year,
                observation_frequency=frequency,
                scheme=scheme, shocks=shocks,
            )
            for option, price in pricer.all_prices().items():
                rows.append({
                    "parameter": parameter,
                    "value": value,
                    "frequency": frequency,
                    "option": option,
                    "price": price,
                })
    return pd.DataFrame(rows)


def plot_scan(
    scan_df: pd.DataFrame,
    options: Iterable[str],
    *,
    title: str | None = None,
) -> None:
    """Plot selected option-price series from a parameter scan.

    Parameters
    ----------
    scan_df : pandas.DataFrame
        Output from :func:`parameter_scan`.
    options : iterable of str
        Option names to plot, for example ``"vanilla_call"`` or
        ``"asian_arithmetic_fixed_call"``.
    title : str, optional
        Figure title.

    Returns
    -------
    None
        The function creates and displays a Matplotlib figure.

    Notes
    -----
    One line is drawn for each combination of option name and observation
    frequency found in ``scan_df``.
    """
    selected = scan_df[scan_df["option"].isin(options)]
    for (option, frequency), group in selected.groupby(["option", "frequency"]):
        plt.plot(group["value"], group["price"], label=f"{option} ({frequency}/yr)")
    plt.xlabel(scan_df["parameter"].iloc[0])
    plt.ylabel("Monte Carlo price")
    if title:
        plt.title(title)
    plt.legend()
    plt.grid(alpha=0.25)
    plt.show()
