# Coupled Fourier analysis of the multi-moment method

Scripts and data for the paper

> A. Hokpunna, *Coupled Fourier analysis of the multi-moment method for diffusion
> and convection–diffusion*, manuscript in preparation.

Multi-moment schemes evolve two unknowns per cell: the point value (PV) and the
cell average (CV). A single wave then excites two modes of the scheme, a primary
(physical) and a secondary (spurious) one. This repository contains the scripts
that compute how both modes appear in PV and CV for `0 < kh < 2 pi`, in convection,
in diffusion and in both together, and the checks of the analytical results.

Seven schemes are covered: the explicit schemes MMEX4, MMEX6, MMEX8 and MMEX10, and
the compact schemes MMCOM6, MMCOM8 and MMCOM10. The number is the order of accuracy.
The coefficients are listed in Table 1 of the paper.

## Structure

```
checks/             tests of the propositions
figures/<name>/     one folder per figure
    <name>_data.py  computes the data
    *.dat           data that are plotted
    <name>.tex      draws the figure (pgfplots)
    <name>.pdf      figure as used in the paper
requirements.txt    Python packages
```

## Quick start

```
pip install -r requirements.txt

# run a check
python checks/signs_and_rates_check.py

# reproduce a figure
cd figures/fig_transition
python fig_transition_data.py
pdflatex fig_transition.tex
pdflatex fig_transition.tex
```

The figure scripts and `step_limit_check.py` need only NumPy. The other checks also need SciPy, mpmath and SymPy.
Tested with Python 3.13, NumPy 2.5, SciPy 1.18, mpmath 1.3 and SymPy 1.14. Each script
finishes in less than a minute.

## Which file tests which result

| Result in the paper | File in `checks/` | Test | Schemes |
|---|---|---|---|
| Proposition 2, conditions for the undulation | `signs_and_rates_check.py` | `T_D < 1` and `B2 + 2 B1 > 0` for all `0 < kh < 2 pi`, by exact series and interval arithmetic (`B1 > 0` is Proposition 6) | all seven |
| Proposition 5, conserved norm | `second_mode_and_norm_check.py` | random data on 40 cells, advanced by the matrix exponential up to `at/h = 50` | MMEX4, MMEX6, MMEX8, central active flux |
| | `norm_weight_arbitrary_order.py` | the same test for wider and compact stencils | seven schemes of maximal order, orders 4 to 16 |
| Proposition 6 and Table 2, positive weight | `norm_weight_arbitrary_order.py` | weight at 4001 wavenumbers, coefficients from exact fractions | 360 schemes, orders 2 to 40 |
| Proposition 7, primary and secondary rate | `signs_and_rates_check.py` | position of both eigenvalues at 1500 wavenumbers, double precision | all seven |
| Corollary 2, change of sign | `signs_and_rates_check.py` | signs of the coupling terms (exact); PV decays first beyond `kh = pi` (interval arithmetic); number of sign changes at 1500 wavenumbers | all seven |
| Proposition 8, size of the secondary mode | `second_mode_and_norm_check.py` | leading terms of Table 4 against the exact decomposition, 60 digits | MMEX4, MMEX6, MMEX8 |
| Proposition 10, order of the decay rates | `signs_and_rates_check.py` | assumptions of the proposition, by exact counts of zeros | all seven |
| Section 6.1, largest decay rate | `signs_and_rates_check.py` | both rates lie between 0 and the long-wave limit, by exact counts of zeros | all seven |
| Section 6.1, step limits and transient growth | `step_limit_check.py` | limit of pure diffusion from Table 1; cell Péclet number up to which it holds, by bisection; largest growth of the norm at sampled wavenumbers and `Gamma` from 0 to 100 | all seven |

What to expect:

- `signs_and_rates_check.py` prints `True` for every condition and `violations: 0`
  for every scheme.
- `norm_weight_arbitrary_order.py` prints positive smallest weights and changes of
  the norm at rounding level.
- `second_mode_and_norm_check.py` prints changes of the norm at rounding level, and
  ratios to the predicted leading terms that tend to one as `kh` decreases.
- `step_limit_check.py` prints `2.746` for MMEX4 and `3.069` for MMEX8 as the largest
  `Gamma`, and growth factors of at most `1.225` up to 90 % of the limit.

The other propositions are proved in the paper and have no separate check.

## Figures

| Figure | Folder | Shows | Compared with a simulation |
|---|---|---|---|
| 1 | `fig_modes_conv` | The two modes of pure convection | |
| 2 | `fig_parts` | Primary and secondary part of PV and CV, convection | |
| 3 | `fig_transition` | Amplitude, local speed and mean speed of PV and CV, convection | yes |
| 4 | `fig_packet` | A wave packet separates the two modes, convection | yes |
| 5 | `fig_bounded` | Bounded amplitudes and the unbounded CV ratio, convection | yes |
| 6 | `fig_modes_diff` | The two modes of pure diffusion | |
| 7 | `fig_rates` | Initial rates and eigenvalues in pure diffusion | |
| 8 | `fig_reversal` | Change of sign of PV in diffusion | |
| 9 | `fig_damped` | Amplitude and speed with convection and diffusion | yes |
| 10 | `fig_convdiff` | Eigenvalue branches near `kh = pi` and the Runge–Kutta limit | |
| 11 | `fig_maxrate` | Largest decay rate against the order of the scheme | |
| 12 | `fig_rk4` | The two modes under Runge–Kutta integration | yes |
| 13 | `fig_example` | Sign change of a decaying wave and spectrum of a pulse, diffusion | yes |
| B.1 | `fig_dg` | Nodal discontinuous Galerkin scheme; also prints Table B.1 | |

The simulations use the stencils of the scheme with classical four-stage Runge–Kutta
integration.

## Names in the data files

- `kh_over_pi`: wavenumber times grid spacing, divided by pi.
- `share_PV`, `share_CV`: initial amplitude coefficient of the secondary mode in PV
  and CV, with its sign.
- `P` in some scripts is the cell Péclet number `a h/nu`, written Γ in the paper.
