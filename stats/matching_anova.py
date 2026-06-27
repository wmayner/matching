"""Two-way ANOVA + post-hoc Tukey for the matching experiment (Fig 8).

The same analysis is in ``matching-anova.ipynb`` (R: tidyverse + car).

Input: ``matching_max_difference.csv`` — the maximum mean matching difference per
trial, written by ``fig-08-matching.ipynb``. Columns used: ``system`` (B1/B2),
``env`` (segment/centered_odd), ``value`` (matching difference).

Result: interaction F(1, 124) = 20.23, p < 0.001; no significant main effects.

Run:  uv run --with statsmodels python stats/matching_anova.py
"""

from pathlib import Path

import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multicomp import pairwise_tukeyhsd

CSV = Path(__file__).parent / "matching_max_difference.csv"


def main() -> None:
    df = pd.read_csv(CSV)

    model = smf.ols("value ~ C(system) * C(env)", data=df).fit()
    anova = sm.stats.anova_lm(model, typ=2)
    print("Two-way ANOVA (value ~ system * env):\n")
    print(anova, "\n")

    interaction = anova.loc["C(system):C(env)"]
    resid_df = int(anova.loc["Residual", "df"])
    print(
        f"Interaction: F(1, {resid_df}) = {interaction['F']:.2f}, "
        f"p = {interaction['PR(>F)']:.2g}\n"
    )

    # Post-hoc Tukey across the four system×environment groups.
    df = df.assign(group=df["system"] + ":" + df["env"])
    tukey = pairwise_tukeyhsd(endog=df["value"], groups=df["group"], alpha=0.05)
    print("Post-hoc Tukey HSD (system:env groups):\n")
    print(tukey)


if __name__ == "__main__":
    main()
