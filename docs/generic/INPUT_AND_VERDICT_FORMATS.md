# Input, Verdict, and Objective Format Specifications

All tabular inputs use UTF-8 tab-separated values (`\t`) with exact column headers and no empty fields.

## 1. Truth table (`events`: `truth.tsv`)

| Column | Required values | Meaning |
| --- | --- | --- |
| `event_id` | Globally unique identifier (`[A-Za-z0-9][A-Za-z0-9_.-]{0,79}`) | Aligned truth event across all frameworks. |
| `sample` | Declared key in `aggregation.samples` | Biological sample or cohort stratum. |
| `coverage` | Declared key in `aggregation.coverage` | Sequencing coverage / experimental condition stratum. |
| `truth` | `"PRESENT"`, `"ABSENCE"`, or `"UNKNOWN"` | Reference truth-state label. |

Rules:
- Every `(sample, coverage, class)` combination across `samples`, `coverage`, and `{"PRESENT", "ABSENCE"}` must contain **at least one** labeled event (`Empty supervised group` otherwise).
- Rows labeled `"UNKNOWN"` are valid events (all frameworks must still emit `"DETECTED"` or `"MISSED"` for them to prove full universe alignment), but they are **excluded** from supervised objective bitmasks so flipping any `UNKNOWN` verdict cannot change `C`, `D`, or `W`.

## 2. Precomputed verdict table (`*.verdicts.tsv`)

| Column | Required values | Meaning |
| --- | --- | --- |
| `component_id` | Valid registered `component_id` in that framework | Component evaluated. |
| `event_id` | Exact `event_id` from `truth.tsv` | Aligned truth event. |
| `verdict` | `"DETECTED"` or `"MISSED"` | Standardized binary detection call for `(component_id, event_id)`. |

Every `(component_id, event_id)` pair in the framework must appear **exactly once**.

## 3. Precomputed work table (`*.work.tsv`)

| Column | Required values | Meaning |
| --- | --- | --- |
| `component_id` | Valid registered `component_id` in that framework | Component evaluated. |
| `measured_work_seconds` | Finite number in `[0, 1e12]` | Measured exact evaluation time recorded toward `budget_seconds`. |

Note: `measured_work_seconds` records realized evaluation work per component. It is distinct from `cost_prior_seconds` (the framework-level planning price used in `EHG / cost_prior_seconds`) and from `unlocked_configurations` (the number of new joint tuples composed when selecting that component).

## 4. `N`-framework consensus composition math (`C + D + W = 1`)

For a joint configuration $k = (c_1, \dots, c_N)$ spanning $N \ge 2$ frameworks, each framework $f$ contributes an aligned bitmask $M_{c_f}$ of length $|E|$ where bit $e = 1$ means `"DETECTED"` and $0$ means `"MISSED"`:

- **Consensus Detected:** $M_{\text{all\_det}}(k) = \bigcap_{f=1}^{N} M_{c_f}$ (all $N$ frameworks detected event $e$).
- **Any Detected:** $M_{\text{any\_det}}(k) = \bigcup_{f=1}^{N} M_{c_f}$.
- **Consensus Missed:** $M_{\text{all\_miss}}(k) = M_{\text{any\_det}}(k)^{\complement} \equiv \mathbf{1}_{E} \oplus M_{\text{any\_det}}(k)$ (all $N$ frameworks missed event $e$).

Within each supervised stratum $(s, g, y)$ with count $n_{s,g,y} > 0$:

- When $y = \text{PRESENT}$:
  - **Correct Consensus ($C$):** all $N$ frameworks detected the present SV ($\text{bit\_count}(M_{s,g,\text{PRESENT}} \cap M_{\text{all\_det}})$).
  - **Wrong Consensus ($W$):** all $N$ frameworks missed the present SV ($\text{bit\_count}(M_{s,g,\text{PRESENT}} \cap M_{\text{all\_miss}})$).
  - **Disagreement ($D$):** frameworks disagreed ($n_{s,g,\text{PRESENT}} - C - W$).
- When $y = \text{ABSENCE}$:
  - **Correct Consensus ($C$):** all $N$ frameworks missed the absent site ($\text{bit\_count}(M_{s,g,\text{ABSENCE}} \cap M_{\text{all\_miss}})$).
  - **Wrong Consensus ($W$):** all $N$ frameworks falsely detected the absent site ($\text{bit\_count}(M_{s,g,\text{ABSENCE}} \cap M_{\text{all\_det}})$).
  - **Disagreement ($D$):** frameworks disagreed ($n_{s,g,\text{ABSENCE}} - C - W$).

Macro aggregation computes, for $X \in \{C, D, W\}$:

$$y\_X_{\mathrm{macro}}(k) = \sum_{s} w_s \sum_{g} w_g \frac{X_{s,g,y}(k)}{n_{s,g,y}}, \qquad X_{\mathrm{macro}}(k) = w_{\mathrm{PRESENT}} \cdot \mathrm{PRESENT}\_X_{\mathrm{macro}}(k) + w_{\mathrm{ABSENCE}} \cdot \mathrm{ABSENCE}\_X_{\mathrm{macro}}(k)$$

for $y \in \{\mathrm{PRESENT}, \mathrm{ABSENCE}\}$ and $X \in \{C, D, W\}$.

Because $M_{\text{all\_det}}$ and $M_{\text{all\_miss}}$ are disjoint and weights normalize to $1$, **$C_{\mathrm{macro}}(k) + D_{\mathrm{macro}}(k) + W_{\mathrm{macro}}(k) = 1$** holds to floating-point precision for any $N \ge 2$. The surrogate optimizes the 2D minimization vector $(D_{\mathrm{macro}}, W_{\mathrm{macro}})$.
