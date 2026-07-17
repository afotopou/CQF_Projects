"""Monte Carlo path simulation and option-pricing utilities.

The module contains three main components:

1. :class:`GBMPathGenerator` simulates geometric Brownian motion paths.
2. :class:`MonteCarloOptionPricing` prices path-dependent options from those paths.
3. :class:`BlackScholesModel` provides selected analytical benchmarks.

The code is designed for teaching, experimentation, and notebook analysis rather
than production trading systems.

Examples
--------
Generate paths and price a vanilla, Asian, and lookback option::

    from mc_pricing import GBMPathGenerator, MonteCarloOptionPricing

    generator = GBMPathGenerator(
        S0=100,
        rate=0.05,
        sigma=0.20,
        dte=1.0,
        nsim=10_000,
        timesteps=252,
        scheme="euler",
        seed=42,
    )
    paths = generator.simulate()

    pricer = MonteCarloOptionPricing(
        S0=100,
        strike=100,
        rate=0.05,
        sigma=0.20,
        dte=1.0,
        nsim=10_000,
        timesteps=252,
        frequency=12,
        EMpaths=paths,
    )

    print(pricer.vanillaoption)
    print(pricer.asianoptionAfixed)
    print(pricer.lookbackfixed)

Compare a European call with the Black--Scholes value::

    from mc_pricing import OptionInputs, BlackScholesModel

    inputs = OptionInputs(
        option_type="call",
        spot_price=100,
        strike_price=100,
        time_to_expiry=1.0,
        risk_free_rate=0.05,
        volatility=0.20,
    )
    analytical_price = BlackScholesModel(inputs=inputs).price

Notes
-----
``timesteps`` is retained as an input alias for compatibility with the original
notebook. It means simulation steps per year, not the total number of rows in
the path array. The returned path array includes the initial price and therefore
has ``round(T * timesteps) + 1`` rows.
"""
from __future__ import annotations

from typing import Literal
import numpy as np
from scipy.stats import norm
from pydantic import BaseModel, ConfigDict, Field, model_validator


class GBMPathGenerator(BaseModel):
    """Generate geometric Brownian motion asset-price paths.

    Parameters
    ----------
    S0 : float
        Initial underlying price.
    rate, r : float
        Continuously compounded annual risk-free rate.
    sigma : float
        Annualized volatility.
    dte, T : float
        Time to expiry in years.
    nsim, N : int
        Number of simulated paths.
    timesteps, steps_per_year : int, default 252
        Number of simulation intervals per year.
    scheme : {"euler", "milstein", "exact"}, default "euler"
        Path-generation method.
    seed : int, optional
        Seed used when shocks are generated internally.
    """
    model_config = ConfigDict(populate_by_name=True)

    S0: float = Field(gt=0, description="Initial underlying price")
    r: float = Field(ge=0, le=1, alias="rate")
    sigma: float = Field(gt=0, le=3)
    T: float = Field(gt=0, le=10, alias="dte")
    N: int = Field(gt=0, le=1_000_000, alias="nsim")
    steps_per_year: int = Field(default=252, gt=0, alias="timesteps")
    scheme: Literal["euler", "milstein", "exact"] = "euler"
    seed: int | None = None

    @property
    def discount_factor(self) -> float:
        """Return the continuously compounded discount factor.

        Returns
        -------
        float
            ``exp(-r * T)``, where ``r`` is the annual risk-free rate and
            ``T`` is time to expiry in years.
        """
        return float(np.exp(-self.r * self.T))

    @property
    def n_steps(self) -> int:
        """Return the total number of simulation intervals.

        Returns
        -------
        int
            Rounded product of time to expiry and simulation steps per year.
        """
        return int(round(self.T * self.steps_per_year))

    def simulate(self, shocks: np.ndarray | None = None) -> np.ndarray:
        """Simulate geometric Brownian motion price paths.

        Parameters
        ----------
        shocks : numpy.ndarray, optional
            Standard-normal innovations with shape ``(n_steps, N)``. Supplying
            shocks is useful for common-random-number comparisons. When omitted,
            innovations are generated using ``seed``.

        Returns
        -------
        numpy.ndarray
            Simulated prices with shape ``(n_steps + 1, N)``. Row zero contains
            the initial spot price and the final row contains terminal prices.

        Raises
        ------
        ValueError
            If supplied shocks do not have shape ``(n_steps, N)``.

        Notes
        -----
        ``scheme='euler'`` and ``scheme='milstein'`` apply discrete numerical
        approximations. ``scheme='exact'`` uses the exact GBM transition over
        each time interval.
        """
        dt = self.T / self.n_steps
        if shocks is None:
            rng = np.random.default_rng(self.seed)
            shocks = rng.standard_normal((self.n_steps, self.N))
        else:
            shocks = np.asarray(shocks, dtype=float)
            expected = (self.n_steps, self.N)
            if shocks.shape != expected:
                raise ValueError(f"shocks must have shape {expected}, got {shocks.shape}")

        paths = np.empty((self.n_steps + 1, self.N), dtype=float)
        paths[0] = self.S0

        if self.scheme == "exact":
            increments = (self.r - 0.5 * self.sigma**2) * dt + self.sigma * np.sqrt(dt) * shocks
            paths[1:] = self.S0 * np.exp(np.cumsum(increments, axis=0))
            return paths

        for t in range(self.n_steps):
            z = shocks[t]
            if self.scheme == "euler":
                multiplier = 1 + self.r * dt + self.sigma * np.sqrt(dt) * z
            else:
                dw = np.sqrt(dt) * z
                multiplier = (
                    1 + self.r * dt + self.sigma * dw
                    + 0.5 * self.sigma**2 * (dw**2 - dt)
                )
            paths[t + 1] = paths[t] * multiplier
        return paths

    @property
    def simulatepath(self) -> np.ndarray:
        """Simulate paths using the original notebook's property name.

        Returns
        -------
        numpy.ndarray
            The same output as :meth:`simulate`.

        Notes
        -----
        Accessing this property performs a new simulation. Prefer
        :meth:`simulate` in new code because the method call makes this behavior
        explicit.
        """
        return self.simulate()


# Compatibility names used in the original notebook.
EulerM = GBMPathGenerator
EulerMS = GBMPathGenerator


class Milstein(GBMPathGenerator):
    """Convenience subclass that fixes the path scheme to Milstein.

    Parameters
    ----------
    See :class:`GBMPathGenerator`.
    """
    scheme: Literal["milstein"] = "milstein"


class MonteCarloOptionPricing(BaseModel):
    """Price vanilla, Asian, and lookback options from simulated paths.

    Parameters
    ----------
    S0 : float
        Initial underlying price.
    strike, K : float
        Option strike price.
    rate, r : float
        Continuously compounded annual risk-free rate.
    sigma : float
        Annualized volatility associated with the simulated process.
    dte, T : float
        Time to expiry in years.
    nsim, N : int
        Number of path columns in ``EMpaths``.
    timesteps, steps_per_year : int, default 252
        Simulation intervals per year used to create ``EMpaths``.
    frequency, observation_frequency : int, default 252
        Observations per year used for Asian averages and lookback extrema.
    EMpaths, paths : numpy.ndarray
        Price-path array with shape ``(round(T * steps_per_year) + 1, N)``.

    Notes
    -----
    Every payoff property returns ``[call_price, put_price]``.
    """
    model_config = ConfigDict(populate_by_name=True, arbitrary_types_allowed=True)

    S0: float = Field(gt=0)
    K: float = Field(gt=0, alias="strike")
    r: float = Field(ge=0, le=1, alias="rate")
    sigma: float = Field(gt=0, le=3)
    T: float = Field(gt=0, le=10, alias="dte")
    N: int = Field(gt=0, le=1_000_000, alias="nsim")
    steps_per_year: int = Field(default=252, gt=0, alias="timesteps")
    observation_frequency: int = Field(default=252, gt=0, alias="frequency")
    paths: np.ndarray = Field(alias="EMpaths")

    @model_validator(mode="after")
    def validate_paths(self):
        """Validate and normalize the supplied simulation paths.

        Returns
        -------
        MonteCarloOptionPricing
            The validated model instance.

        Raises
        ------
        ValueError
            If paths are not two-dimensional, have incompatible dimensions,
            contain non-positive prices, or use an observation frequency greater
            than the simulation frequency.
        """
        self.paths = np.asarray(self.paths, dtype=float)
        expected_rows = int(round(self.T * self.steps_per_year)) + 1
        if self.paths.ndim != 2:
            raise ValueError("EMpaths must be a two-dimensional array")
        if self.paths.shape[1] != self.N:
            raise ValueError(f"EMpaths must have {self.N} columns")
        if self.paths.shape[0] != expected_rows:
            raise ValueError(f"EMpaths must have {expected_rows} rows")
        if self.observation_frequency > self.steps_per_year:
            raise ValueError("frequency cannot exceed timesteps per year")
        if np.any(self.paths <= 0):
            raise ValueError("all simulated prices must be positive")
        return self

    @property
    def df(self) -> float:
        """Return the risk-free discount factor used for all payoffs.

        Returns
        -------
        float
            ``exp(-r * T)``.
        """
        return float(np.exp(-self.r * self.T))

    def _observed_paths(self) -> np.ndarray:
        """Sample simulated paths at the requested observation frequency.

        Returns
        -------
        numpy.ndarray
            Subsampled path matrix including the initial and terminal prices.
            Rows correspond approximately to ``observation_frequency`` points
            per year.

        Notes
        -----
        Evenly spaced integer indices are used. Duplicate indices caused by
        rounding are removed.
        """
        n_obs = max(1, int(round(self.T * self.observation_frequency)))
        idx = np.linspace(0, self.paths.shape[0] - 1, n_obs + 1, dtype=int)
        return self.paths[np.unique(idx)]

    @staticmethod
    def _pair(call: np.ndarray, put: np.ndarray, df: float) -> list[float]:
        """Discount and average call and put payoff vectors.

        Parameters
        ----------
        call : numpy.ndarray
            Simulated call payoffs.
        put : numpy.ndarray
            Simulated put payoffs.
        df : float
            Discount factor applied to both expected payoffs.

        Returns
        -------
        list[float]
            Two values in the fixed order ``[call_price, put_price]``.
        """
        return [float(df * np.mean(call)), float(df * np.mean(put))]

    @property
    def vanillaoption(self) -> list[float]:
        """Price European vanilla call and put options.

        Returns
        -------
        list[float]
            Discounted Monte Carlo estimates in the order ``[call, put]``.
        """
        terminal = self.paths[-1]
        return self._pair(np.maximum(terminal - self.K, 0), np.maximum(self.K - terminal, 0), self.df)

    @property
    def asianoptionAfixed(self) -> list[float]:
        """Price fixed-strike arithmetic-average Asian options.

        Returns
        -------
        list[float]
            Discounted prices in the order ``[call, put]``.
        """
        avg = self._observed_paths().mean(axis=0)
        return self._pair(np.maximum(avg - self.K, 0), np.maximum(self.K - avg, 0), self.df)

    @property
    def asianoptionGfixed(self) -> list[float]:
        """Price fixed-strike geometric-average Asian options.

        Returns
        -------
        list[float]
            Discounted prices in the order ``[call, put]``.
        """
        avg = np.exp(np.log(self._observed_paths()).mean(axis=0))
        return self._pair(np.maximum(avg - self.K, 0), np.maximum(self.K - avg, 0), self.df)

    @property
    def asianoptionAfloat(self) -> list[float]:
        """Price floating-strike arithmetic-average Asian options.

        Returns
        -------
        list[float]
            Discounted prices in the order ``[call, put]``.
        """
        avg = self._observed_paths().mean(axis=0)
        terminal = self.paths[-1]
        return self._pair(np.maximum(terminal - avg, 0), np.maximum(avg - terminal, 0), self.df)

    @property
    def asianoptionGfloat(self) -> list[float]:
        """Price floating-strike geometric-average Asian options.

        Returns
        -------
        list[float]
            Discounted prices in the order ``[call, put]``.
        """
        avg = np.exp(np.log(self._observed_paths()).mean(axis=0))
        terminal = self.paths[-1]
        return self._pair(np.maximum(terminal - avg, 0), np.maximum(avg - terminal, 0), self.df)

    @property
    def lookbackfixed(self) -> list[float]:
        """Price fixed-strike lookback call and put options.

        Returns
        -------
        list[float]
            Discounted prices in the order ``[call, put]``.
        """
        observed = self._observed_paths()
        maximum, minimum = observed.max(axis=0), observed.min(axis=0)
        return self._pair(np.maximum(maximum - self.K, 0), np.maximum(self.K - minimum, 0), self.df)

    @property
    def lookbackfloat(self) -> list[float]:
        """Price floating-strike lookback call and put options.

        Returns
        -------
        list[float]
            Discounted prices in the order ``[call, put]``.
        """
        observed = self._observed_paths()
        terminal = self.paths[-1]
        maximum, minimum = observed.max(axis=0), observed.min(axis=0)
        return self._pair(np.maximum(terminal - minimum, 0), np.maximum(maximum - terminal, 0), self.df)

    def all_prices(self) -> dict[str, float]:
        """Calculate every Monte Carlo option price supported by the class.

        Returns
        -------
        dict[str, float]
            Flat dictionary containing call and put estimates for vanilla,
            arithmetic and geometric Asian, and fixed- and floating-strike
            lookback options.
        """
        pairs = {
            "vanilla": self.vanillaoption,
            "asian_arithmetic_fixed": self.asianoptionAfixed,
            "asian_geometric_fixed": self.asianoptionGfixed,
            "asian_arithmetic_float": self.asianoptionAfloat,
            "asian_geometric_float": self.asianoptionGfloat,
            "lookback_fixed": self.lookbackfixed,
            "lookback_float": self.lookbackfloat,
        }
        return {
            f"{name}_{side}": values[i]
            for name, values in pairs.items()
            for i, side in enumerate(("call", "put"))
        }


OptionType = Literal[
    "call", "put", "asian_geo_call", "asian_geo_put",
    "lbk_fixed_call", "lbk_fixed_put", "lbk_float_call", "lbk_float_put",
]


class OptionInputs(BaseModel):
    """Validated inputs for an analytical option-pricing formula.

    Parameters
    ----------
    option_type : OptionType
        Analytical payoff formula to evaluate.
    spot_price : float
        Current underlying price.
    strike_price : float
        Strike price or the corresponding initial extremum convention.
    time_to_expiry : float
        Time to expiry in years.
    risk_free_rate : float
        Continuously compounded annual risk-free rate.
    volatility : float
        Annualized underlying volatility.
    """
    option_type: OptionType
    spot_price: float = Field(gt=0)
    strike_price: float = Field(gt=0)
    time_to_expiry: float = Field(gt=0)
    risk_free_rate: float = Field(gt=0, le=1)
    volatility: float = Field(gt=0)


class BlackScholesModel(BaseModel):
    """Evaluate selected closed-form option-pricing benchmarks.

    Parameters
    ----------
    inputs : OptionInputs
        Validated market and contract inputs specifying the option formula.
    """
    inputs: OptionInputs

    @property
    def d1(self) -> float:
        """Return the Black--Scholes ``d1`` term.

        Returns
        -------
        float
            Standardized log-moneyness adjusted for risk-free growth and
            volatility.
        """
        i = self.inputs
        return (np.log(i.spot_price / i.strike_price) +
                (i.risk_free_rate + 0.5 * i.volatility**2) * i.time_to_expiry) / (
                i.volatility * np.sqrt(i.time_to_expiry))

    @property
    def d2(self) -> float:
        """Return the Black--Scholes ``d2`` term.

        Returns
        -------
        float
            ``d1 - volatility * sqrt(time_to_expiry)``.
        """
        return self.d1 - self.inputs.volatility * np.sqrt(self.inputs.time_to_expiry)

    @property
    def price(self) -> float:
        """Calculate the selected analytical option price.

        Returns
        -------
        float
            Analytical value for the option type specified in ``inputs``.

        Notes
        -----
        European call and put values use the standard Black--Scholes formulas.
        Geometric Asian and lookback values retain the conventions used in the
        original notebook. The lookback formulas require a strictly positive
        risk-free rate because the rate appears in a denominator.
        """
        i, d1, d2 = self.inputs, self.d1, self.d2
        if i.option_type == "call":
            return float(i.spot_price * norm.cdf(d1) -
                         i.strike_price * np.exp(-i.risk_free_rate * i.time_to_expiry) * norm.cdf(d2))
        if i.option_type == "put":
            return float(i.strike_price * np.exp(-i.risk_free_rate * i.time_to_expiry) * norm.cdf(-d2) -
                         i.spot_price * norm.cdf(-d1))

        if i.option_type.startswith("asian_geo"):
            sigma_g = i.volatility / np.sqrt(3)
            rho = ((i.risk_free_rate - 0.5 * i.volatility**2) + sigma_g**2) / 2
            d1g = (np.log(i.spot_price / i.strike_price) +
                   (rho + 0.5 * sigma_g**2) * i.time_to_expiry) / (
                   sigma_g * np.sqrt(i.time_to_expiry))
            d2g = d1g - sigma_g * np.sqrt(i.time_to_expiry)
            if i.option_type.endswith("call"):
                value = np.exp(-i.risk_free_rate * i.time_to_expiry) * (
                    np.exp(rho * i.time_to_expiry) * i.spot_price * norm.cdf(d1g)
                    - i.strike_price * norm.cdf(d2g))
            else:
                value = np.exp(-i.risk_free_rate * i.time_to_expiry) * (
                    i.strike_price * norm.cdf(-d2g)
                    - np.exp(rho * i.time_to_expiry) * i.spot_price * norm.cdf(-d1g))
            return float(value)

        # Lookback formulas below follow the notebook's convention that the
        # running minimum/maximum at inception equals the strike.
        power = -2 * i.risk_free_rate / i.volatility**2
        scale = i.spot_price * np.exp(-i.risk_free_rate * i.time_to_expiry) * (
            i.volatility**2 / (2 * i.risk_free_rate))
        shift = 2 * i.risk_free_rate / i.volatility * np.sqrt(i.time_to_expiry)
        ratio_term = (i.spot_price / i.strike_price) ** power

        if i.option_type == "lbk_fixed_call":
            value = (i.spot_price * norm.cdf(d1)
                     - i.strike_price * np.exp(-i.risk_free_rate * i.time_to_expiry) * norm.cdf(d2)
                     + scale * (-ratio_term * norm.cdf(d1 - shift)
                                + np.exp(i.risk_free_rate * i.time_to_expiry) * norm.cdf(d1)))
        elif i.option_type == "lbk_fixed_put":
            value = (-i.spot_price * norm.cdf(-d1)
                     + i.strike_price * np.exp(-i.risk_free_rate * i.time_to_expiry) * norm.cdf(-d2)
                     + scale * (ratio_term * norm.cdf(-d1 + shift)
                                - np.exp(i.risk_free_rate * i.time_to_expiry) * norm.cdf(-d1)))
        elif i.option_type == "lbk_float_call":
            value = (i.spot_price * norm.cdf(d1)
                     - i.strike_price * np.exp(-i.risk_free_rate * i.time_to_expiry) * norm.cdf(d2)
                     + scale * (ratio_term * norm.cdf(-d1 + shift)
                                - np.exp(i.risk_free_rate * i.time_to_expiry) * norm.cdf(-d1)))
        else:
            value = (-i.spot_price * norm.cdf(-d1)
                     + i.strike_price * np.exp(-i.risk_free_rate * i.time_to_expiry) * norm.cdf(-d2)
                     + scale * (-ratio_term * norm.cdf(d1 - shift)
                                + np.exp(i.risk_free_rate * i.time_to_expiry) * norm.cdf(d1)))
        return float(value)
