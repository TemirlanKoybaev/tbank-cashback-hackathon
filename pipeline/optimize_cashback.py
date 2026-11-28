"""Quarterly cashback selection with the service objective and submission constraints."""

from collections.abc import Sequence

import numpy as np
import polars as pl
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array, csc_array, hstack, vstack

ACTION_KEY = ["segment_id", "category_id", "rate_pct"]
SUBMISSION_KEY = ["user_id", "month", "category_id"]
SUBMISSION_COLUMNS = [*SUBMISSION_KEY, "rate_pct"]


def score_expression(
    margin: pl.Expr,
    turnover_delta: pl.Expr,
    cashback: pl.Expr,
    cashback_weight: float = 0.7,
) -> pl.Expr:
    return margin * turnover_delta - cashback_weight * cashback


def allowed_rates(categories: pl.DataFrame, rates: Sequence[int]) -> pl.DataFrame:
    return (
        categories.filter(pl.col("eligible") == 1)
        .select("category_id", "m_c", "r_max_pct")
        .join(pl.DataFrame({"rate_pct": sorted(set(rates))}), how="cross")
        .filter((pl.col("rate_pct") > 0) & (pl.col("rate_pct") <= pl.col("r_max_pct")))
        .drop("r_max_pct")
    )


def build_candidates(
    forecasts: pl.DataFrame,
    members: pl.DataFrame,
    baseline: pl.LazyFrame,
    allowed: pl.DataFrame,
    horizon: int,
    *,
    cashback_weight: float = 0.7,
) -> pl.DataFrame:
    """Forecasts contain quarterly sums for each action's assigned segment."""
    if horizon < 1 or members["user_id"].n_unique() != members.height:
        raise ValueError("A positive horizon and one segment per user are required.")
    sizes = members.group_by("segment_id").agg(pl.len().alias("clients"))
    organic = (
        baseline.join(members.lazy(), on="user_id", how="inner")
        .group_by("segment_id", "category_id")
        .agg(pl.sum("mean_monthly_gross_rub").alias("organic"))
        .collect(engine="streaming")
    )
    return (
        forecasts.join(
            allowed, on=["category_id", "rate_pct"], how="inner", validate="m:1"
        )
        .join(sizes, on="segment_id", how="inner", validate="m:1")
        .join(organic, on=["segment_id", "category_id"], how="left", validate="m:1")
        .with_columns(
            (pl.col("spend_with_rub") - pl.col("spend_without_rub")).alias(
                "delta_turnover_rub"
            ),
            (pl.col("spend_with_rub") * pl.col("rate_pct") / 100).alias(
                "expected_cashback_rub"
            ),
            (pl.col("organic").fill_null(0) * pl.col("rate_pct") / 100 * horizon).alias(
                "budget_cost_rub"
            ),
            (pl.col("clients").cast(pl.Int64) * horizon).alias("submission_rows"),
        )
        .with_columns(
            score_expression(
                pl.col("m_c"),
                pl.col("delta_turnover_rub"),
                pl.col("expected_cashback_rub"),
                1.0,
            ).alias("incremental_profit_rub"),
            score_expression(
                pl.col("m_c"),
                pl.col("delta_turnover_rub"),
                pl.col("expected_cashback_rub"),
                cashback_weight,
            ).alias("expected_score_rub"),
        )
        .drop("organic")
    )


def optimize(
    candidates: pl.DataFrame,
    *,
    budget: float,
    max_categories: int = 3,
    min_rows: int = 300,
    scenario_columns: Sequence[str] = (),
    downside_weight: float = 0.0,
    min_profit_rub: float | None = None,
) -> pl.DataFrame:
    """Maximize expected score, optionally mixing in the worst portfolio scenario."""
    if not np.isfinite(budget) or budget < 0 or max_categories < 1 or min_rows < 0:
        raise ValueError("Invalid budget or submission limits.")
    if not 0 <= downside_weight <= 1 or (downside_weight and not scenario_columns):
        raise ValueError(
            "A nonzero downside weight requires scenarios and must be at most one."
        )
    if min_profit_rub is not None and not np.isfinite(min_profit_rub):
        raise ValueError("The profit floor must be finite.")
    candidates = candidates.sort(ACTION_KEY)
    if candidates.is_empty():
        if min_rows or (min_profit_rub is not None and min_profit_rub > 0):
            raise ValueError(
                "No candidate actions can satisfy the submission constraints."
            )
        return candidates
    if candidates.select(pl.col(ACTION_KEY).null_count()).row(0) != (0, 0, 0):
        raise ValueError("Action keys cannot be null.")
    if candidates.select(ACTION_KEY).unique().height != candidates.height:
        raise ValueError("Candidate action keys must be unique.")
    values = candidates["expected_score_rub"].to_numpy().astype(float)
    costs = candidates["budget_cost_rub"].to_numpy().astype(float)
    sizes = candidates["submission_rows"].to_numpy().astype(float)
    if not (
        np.isfinite(values).all()
        and np.isfinite(costs).all()
        and np.isfinite(sizes).all()
        and (costs >= 0).all()
        and (sizes > 0).all()
        and (sizes == np.floor(sizes)).all()
    ):
        raise ValueError("Expected scores, costs and row counts must be valid.")

    n = candidates.height
    _, segment_index = np.unique(
        candidates["segment_id"].to_numpy(), return_inverse=True
    )
    _, category_index = np.unique(
        candidates.select(ACTION_KEY[:2]).to_numpy(), axis=0, return_inverse=True
    )
    n_segments, n_pairs = int(segment_index.max()) + 1, int(category_index.max()) + 1
    money_scale = max(budget, 1.0)
    row_scale = max(min_rows, 1)
    matrix = coo_array(
        (
            np.r_[costs / money_scale, sizes / row_scale, np.ones(2 * n)],
            (
                np.r_[
                    np.zeros(n, dtype=int),
                    np.ones(n, dtype=int),
                    2 + segment_index,
                    2 + n_segments + category_index,
                ],
                np.tile(np.arange(n), 4),
            ),
        ),
        shape=(2 + n_segments + n_pairs, n),
    ).tocsc()
    lower = np.r_[0, min_rows / row_scale, np.zeros(n_segments + n_pairs)]
    upper = np.r_[
        budget / money_scale,
        np.inf,
        np.full(n_segments, max_categories),
        np.ones(n_pairs),
    ]
    if min_profit_rub is not None:
        profit = candidates["incremental_profit_rub"].to_numpy().astype(float)
        if not np.isfinite(profit).all():
            raise ValueError("Predicted profits must be finite.")
        profit_scale = max(1.0, float(np.abs(profit).max()), abs(min_profit_rub))
        matrix = vstack(
            (matrix, csc_array(profit.reshape(1, -1) / profit_scale)), format="csc"
        )
        lower = np.r_[lower, min_profit_rub / profit_scale]
        upper = np.r_[upper, np.inf]
    objective = -values
    integrality = np.ones(n, dtype=int)
    bounds = Bounds(0, 1)
    if downside_weight:
        scenarios = candidates.select(scenario_columns).to_numpy().T.astype(float)
        if not np.isfinite(scenarios).all():
            raise ValueError("Scenario scores must be finite.")
        # The last variable is a scaled lower bound on the portfolio score in every scenario.
        scale = max(1.0, float(np.abs(scenarios).max()))
        matrix = vstack(
            (
                hstack((matrix, csc_array((matrix.shape[0], 1)))),
                csc_array(
                    np.column_stack((-scenarios / scale, np.ones(len(scenarios))))
                ),
            ),
            format="csc",
        )
        lower = np.r_[lower, np.full(len(scenarios), -np.inf)]
        upper = np.r_[upper, np.zeros(len(scenarios))]
        objective = np.r_[objective * (1 - downside_weight), -scale * downside_weight]
        integrality = np.r_[integrality, 0]
        bounds = Bounds(np.r_[np.zeros(n), -np.inf], np.r_[np.ones(n), np.inf])

    solution = milp(
        c=objective,
        integrality=integrality,
        bounds=bounds,
        constraints=LinearConstraint(matrix, lower, upper),
        options={"mip_rel_gap": 0.0},
    )
    if not solution.success:
        error = ValueError if solution.status == 2 else RuntimeError
        raise error(f"Cashback optimization failed: {solution.message}")

    selected = candidates.filter(pl.Series(solution.x[:n] > 0.5))
    if (
        selected["budget_cost_rub"].sum() > budget + max(1e-6, budget * 1e-9)
        or selected["submission_rows"].sum() < min_rows
        or selected.select(ACTION_KEY[:2]).unique().height != selected.height
        or (selected.group_by("segment_id").len()["len"].max() or 0) > max_categories
        or (
            min_profit_rub is not None
            and selected["incremental_profit_rub"].sum() < min_profit_rub - 1e-5
        )
    ):
        raise RuntimeError("Rounded optimizer output violates the constraints.")
    return selected


def make_submission(
    policy: pl.DataFrame,
    members: pl.DataFrame,
    months: Sequence[str],
    *,
    min_rows: int = 300,
    max_categories: int = 3,
) -> pl.DataFrame:
    if (
        not months
        or len(set(months)) != len(months)
        or members["user_id"].n_unique() != members.height
    ):
        raise ValueError("Months must be distinct and each user must have one segment.")
    submission = (
        policy.select(ACTION_KEY)
        .join(members.select("segment_id", "user_id"), on="segment_id", how="inner")
        .join(pl.DataFrame({"month": list(months)}), how="cross")
        .select(SUBMISSION_COLUMNS)
        .sort(SUBMISSION_KEY)
    )
    if (
        submission.height != submission.select(SUBMISSION_KEY).unique().height
        or submission.height < min_rows
        or submission.group_by("user_id", "month")
        .len()
        .filter(pl.col("len") > max_categories)
        .height
    ):
        raise ValueError(
            "Expanded submission violates row count, uniqueness, or per-client limits."
        )
    return submission
