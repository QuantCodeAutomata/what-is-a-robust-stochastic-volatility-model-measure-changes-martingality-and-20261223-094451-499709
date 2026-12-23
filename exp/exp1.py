"""Experiment 1: closure of drift families under Girsanov kernel types.

Table 1, Propositions 2.3 and 2.6, equation (15) and Table 2. Run as ``python -m exp.exp1``;
writes ``results/exp1_*``.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src import closure as cl

RESULTS = Path(__file__).resolve().parents[1] / "results"


def numeric_disagreements() -> list[tuple[str, str]]:
    """Cases where the grid projection contradicts the symbolic closure verdict."""
    bad = []
    for name, spec in cl.SPECIFICATIONS.items():
        for kernel, exponent in zip(cl.KERNEL_TYPES, spec.correction_exponents):
            residual = cl.projection_residual(cl.X**exponent, spec.drift_basis)
            # separates rounding error from the residual of an independent function
            if (residual < 1e-10) != cl.is_closed(spec, kernel):
                bad.append((name, kernel))
    return bad


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    table = pd.DataFrame(cl.table1_rows())
    maps = pd.DataFrame(cl.coefficient_map_rows())
    table.to_csv(RESULTS / "exp1_table1.csv", index=False)
    maps.to_csv(RESULTS / "exp1_coefficient_maps.csv", index=False)

    print("Closure under kernel types, Table 1")
    print(table.to_string(index=False))
    print(f"\nrows matching Table 1: {table['match'].sum()}/{len(table)}")
    affine = [n for n, s in cl.SPECIFICATIONS.items() if cl.is_affine_closed(s)]
    print(f"closed under every affine kernel: {', '.join(affine)}")
    print(f"exponential OU mean under a deterministic kernel: {cl.exp_ou_shifted_mean()}")
    print(f"numeric projection disagreements: {numeric_disagreements() or 'none'}")
    print(f"coefficient identities matching the paper: {maps['match'].sum()}/{len(maps)}")


if __name__ == "__main__":
    main()
