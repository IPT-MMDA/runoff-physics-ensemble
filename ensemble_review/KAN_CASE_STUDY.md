# KAN transfer to low-data catchments

This independent study asks whether a compact symbolic approximation of a
source-trained neural runoff process transfers to a new catchment with fewer
local observations. It does not identify a universal physical law from discharge.

## Run it

In Studio, open **KAN case study**. In the native Gradio interface, open
**KAN low-data case study**. Choose separate source, source-validation and target
cohorts, set the chronological periods and masking policy, and check coverage
before running. Studio uses the existing training worker and shared cancellation
panel. Finished Studio studies can be reopened from the study's saved-results
selector. Gradio supports local execution and the existing remote executor.

### Assign roles and local budgets yourself

The KAN tab initially selects the `good_metrics` cohorts: sources 2009, 2011,
2016, 2019, 2024, 2150, 2141, 2152 and 2151; source-validation 2029, 2030,
2044, 2033 and 2053; targets 2068, 2327 and 2321. These are editable KAN-tab
defaults only; other experiment tabs retain their own selections. Basins absent
from the selected dataset are omitted.

Three **Basin-set preset** checkboxes are available in both KAN interfaces:

| Preset | Source training | Source validation | Targets |
|---|---|---|---|
| Set 1 · good_metrics (initially checked) | 2009, 2011, 2016, 2019, 2024, 2150, 2141, 2152, 2151 | 2029, 2030, 2044, 2033, 2053 | 2068, 2327, 2321 |
| Set 2 · Plessur / Thur / Maggia | 2056, 2078, 2084, 2099, 2102, 2104, 2117, 2243, 2265 | 2063, 2085, 2106, 2119, 2160 | 2185, 2303, 2475 |
| Set 3 · Emme / Kander / Moesa | 2187, 2352, 2372, 2387, 2418, 2473, 2494, 2602, 2620 | 2203, 2346, 2351, 2481, 2606 | 2155, 2469, 2420 |

Checking one of Sets 1–3 adds its basins in their assigned roles; unchecking removes that
set's basins. Other checked sets and manual additions remain selected. Applying
a set corrects any manually assigned conflicting roles for its members. Manual
cohort edits update the preset checkmarks; partial sets appear unchecked. A preset
is disabled if any of its basins is unavailable in the selected dataset.

Multiple checked small sets **combine into one run**, with pooled source and validation
cohorts and all selected targets. They do not launch independent experiments.
To run Set 2 alone, uncheck Set 1 and check Set 2. Presets change only basin roles;
dates, device, selected models, feature isolation and diversion settings are kept.
The concrete basin lists are saved in the run configuration as usual. The sets
use different gauge IDs, but combining them can introduce geographic overlap
between catchments in different roles.

**Set 4 · Hydropower 50** uses the exact fixed 50-basin pool from the main page,
with 35 source training, 10 source-validation and 5 prediction targets. Selecting
it replaces all current basin roles. **Shuffle Set 4** applies a new random
35/10/5 partition of the same pool; each basin appears in exactly one role, and
the partition changes on each click. Review the basin lists before running.
The button is disabled when any pool basin is unavailable. The actual split is
saved with the run, while dates and model settings stay as configured.

Tick catchment checkboxes under **Source catchments**, **Source-validation
catchments** and **Target catchments**. Untick a checkbox to remove a catchment.
Choices persist when you switch role groups, filter the Studio lists, or refresh
coverage; no Ctrl/Cmd selection is required. You define what counts as high or low data for your study.
The platform does not categorize catchments or assign roles based on counts.
Each catchment must have one role, and all three cohorts must be nonempty.

### Monthly target masking (default)

Select source and target basins by role; their natural record lengths do not
need to differ. With `"observation_policy": "monthly_week"`, only one calendar
week of target discharge per training month is exposed to fitting:

- Keep available labels on days 1–7.
- If none are available, use the first later nonempty block: days 8–14,
  15–21, 22–28, or 29–month end.
- Keep a partial week's available labels without filling from another week.
  Months without observations contribute no labels. The training date range
  limits eligibility, including for partial boundary months.

Selection uses dates and availability only, never discharge magnitude. Sources
keep all their available training labels. Weather and all simulated dates remain
continuous, target validation labels remain unused, and target test labels remain
untouched for scoring. At least three retained target labels are required for
models that fit locally. A fully observed year retains 84 target labels.

All methods use the same target mask. Normalization and calibration losses use
only allowed labels. Source-derived KAN discovery stays independent of targets.
Target-only neural baselines fit each target separately; mixed baselines fit
sources plus that one target. No other target's labels enter either fit.

Coverage scanning is optional and reports available counts separately from
actual masked usage. It verifies feasibility rather than assigning high/low-data
roles. A run has one scenario per seed; the result's `budget` field records the
actual retained target label count. Audit exports record exposed training dates
and the masking policy.

### Legacy first-N budgets

Choose `"observation_policy": "first_n"` to reproduce the earlier first-N
available-label protocol. This enables default `observation_budgets` and optional
`target_observation_budgets` overrides in both interfaces. Increasing positive
budgets (minimum three labels) produce nested scenarios. In this legacy mode,
target/mixed neural variants pool selected targets at their respective budgets.
Monthly masking ignores these budget counts and shows its actual retained counts
instead. Existing saved results remain viewable.

Source fitting requires at least three observations by default. The advanced
**Required source observations** setting lets you impose a stricter minimum;
it is a fitting requirement, not a definition of high data. Full preflight also
checks independent validation/test labels and continuous weather coverage.

The previous local 2010–2016 inventory is retained at
`artifacts/kan_case_study/availability_2010_2016.csv` and `.json`. It found that
catchments 4009, 4008 and 2488 each have 2,557 usable observations. Its old threshold
categories are historical; current UI selection uses your assigned roles.

The same pipeline can run without either UI:

```sh
PYTHONPATH=ensemble_review python -m complexity_ensemble.kan_case_study \
  --config ensemble_review/examples/kan_case_study.json \
  --data-root ../datasets/camels_ch \
  --output artifacts/kan_case_study/example
```

The example is a small execution example, not a validated scientific cohort.
For a study, use multiple source and source-validation catchments, several seeds,
multi-year evaluation periods and representative hydrological regimes. The case study has its own **Compute device** selector in both UIs, independent
of the main regional experiment. Choices match the main page: `auto`, `cpu`,
`cuda` and `mps`. Auto chooses CUDA, then Apple Metal, then CPU. Install `pykan`
with the package's `kan` extra.

Teacher training, target calibration and continuous simulation use the selected
device. For CUDA, PyKAN's numerical spline fitting also uses that CUDA device.
For MPS, PyKAN fitting runs on CPU because its spline least-squares operations
are not available on Metal. Pruning, symbolic extraction and scoring run on CPU
for all choices. Extracted expressions execute on the selected device during
calibration and simulation. Data tensors, masks and parameters are moved together;
metrics and exported values return to CPU.

The request and saved configuration carry `device` (default `auto`). Reports and
audit exports record both the requested/resolved device and the hardware used by
each phase. Explicit unavailable devices are rejected for neural/process runs. Benchmark-only
runs always resolve to CPU and record the requested device separately. An example configuration entry is
`"device": "mps"` for an Apple GPU.

## Established hydrological benchmarks

The following opt-in models are available in both KAN interfaces. Choose the
**source → target** variants for the transfer experiment; local-only options are
separate diagnostic controls.

| Model ID | Source knowledge | Target calibration |
|---|---|---|
| `hbv_source_target` | Source-calibrated HBV donor parameters; transfer selected on source-validation basins | None; frozen |
| `hbv_source_tuned` | Same source-derived HBV initialization | Only FC, CFMAX and K1, within validation-selected bounds |
| `gr4j_cemaneige_source_target` | Source-calibrated GR4J/CemaNeige donor parameters; transfer selected on source-validation basins | None; frozen |
| `gr4j_cemaneige_source_tuned` | Same source-derived GR4J/CemaNeige initialization | Only X1, X3 and Kf, within validation-selected bounds |
| `hbv_target_target` | None; local-only control | All 14 coefficients |
| `gr4j_cemaneige_target_target` | None; local-only control | All 4 GR4J + 2 snow coefficients |
| `climatology_target_target` | None; local-only reference | Calendar-month means; absent months use the overall permitted training mean |

HBV uses a lumped HBV-light structure: snow accumulation/melt/refreezing, soil
moisture, upper/lower groundwater stores and triangular routing. GR4J uses
production/routing stores, groundwater exchange and two unit hydrographs, with
the original CemaNeige snow routine.

**Source calibration:** fit all structural coefficients independently for each
source basin using its training-period discharge. A donor library is shared
across the frozen/tuned variants and all observation-budget scenarios for each
architecture and seed. Neither validation nor target labels enter source fitting.

**Transfer selection:** compare two rules on source-validation basins' separate
validation-period discharge, giving each basin equal NMSE weight: (1) median
source coefficients in normalized calibration space, or (2) the nearest source
donor in standardized training-weather descriptors. Descriptors are mean
precipitation, temperature, PET, freezing-day fraction and dry-day fraction;
precipitation/PET means use log1p, and constant source features are ignored.
This initial regionalization uses training weather only, not static catchment
attributes or target discharge. Source-validation selects one rule shared by the
frozen and tuned target variants.

**Limited adaptation:** freeze all but the three listed coefficients. Candidate
adjustment radii are 0.05, 0.15 and 0.30 of each coefficient's normalized global
search range, clipped to global bounds. Positive scale coefficients use log space.
Select the radius by treating source-validation basins as pseudo-targets: adapt
on their masked training-period labels and score their validation-period labels.
Monthly-week masking matches the target rule; in first-N mode selection uses the
smallest default observation budget (or all available labels if fewer remain,
with at least three required). This selection is performed once, before target
fitting, and stays fixed across target-specific budgets and scenarios. It is a
validation-selected restricted adaptation protocol, not unrestricted target
recalibration. Exported reports include initial/final coefficients, frozen
coefficients, adjustment bounds and source-validation candidate scores.

**Target evaluation:** the frozen variant never fits target discharge. The tuned
variant adapts each target independently on exactly the permitted training mask,
then scores the untouched target test period. Target validation discharge is
unused. Source and source-validation cohorts are required for transfer variants;
tuned transfer also needs pseudo-target training labels in source-validation
basins. Local-only controls need neither source cohort. Continuous weather
advances all stores through warm-up, unlabelled days, validation and test;
measured discharge never updates states. All benchmarks run on CPU, ignore the
KAN diversion switch and do not require PyKAN.

Conceptual-model calibration uses SciPy differential evolution, a seeded
population search over documented physical bounds, minimizing training MSE
normalized by training variance. **HBV / GR4J calibration generations**
(`benchmark_iterations`, default 60) and **population per coefficient**
(`benchmark_population`, default 6) are independent of neural/teacher epochs.
Positive scale parameters are searched logarithmically. Reports retain the best
fit even when the generation limit is reached; inspect `converged`,
`optimizer_message` and the loss trace before treating a low score as evidence
against a model. Increase generations/population or repeat seeds if optimization
remains unresolved. Parameters and status appear in `model_fits` and the visible
`audit.benchmark_fits`. Source fits, donor descriptors, transfer selection scores
and the source-validation adaptation dates are saved in `audit.benchmark_transfers`; daily test predictions and per-basin NSE use the ordinary
case-study export path.

These are independent NumPy implementations of the published **lumped**
structures, not executions of the HBV-light or airGR software. Both use a single
snow layer with basin-average weather, and neither includes glacier ice melt,
reservoir dispatch or interbasin hydropower transfers. CemaNeige uses the original
non-hysteretic formulation and the mean-temperature USACE rain/snow transition
(-1 to +3 °C). Its snow-cover threshold uses annualized snowfall from the training
period's weather only. All conceptual stores and routing queues start empty
before the configured forcing-only warm-up.

References: [HBV-light (Seibert & Vis, 2012)](https://doi.org/10.5194/hess-16-3315-2012),
[GR4J (Perrin et al., 2003)](https://doi.org/10.1016/S0022-1694(03)00225-7),
and [CemaNeige/airGR documentation](https://hydrogr.github.io/airGR/).
The GR4J routing/runoff is checked against the published
[HydPy/airGR reference hydrograph](https://hydpy-dev.github.io/hydpy/master/gland_gr4.html#base-example).
Additional tests cover snow retention/release, routing volume, water availability,
withheld-label invariance, independent target calibration and cancellation.

For diagnosis, freeze one basin split and compare the transfer variants with tuned KAN,
process MLP and the existing LSTM. Keep the KAN/MLP diversion setting identical
when isolating their difference. Then repeat with full target training labels
(using first-N budgets equal to the available training count, with per-target
overrides if needed), keeping test dates fixed. A large improvement with full
labels points to sparse calibration/transfer; poor scores even with full labels
call for checking forcings, discharge units/areas, timing, human influence and
missing model processes. Compare per-basin and median NSE alongside the mean;
a few failing basins can dominate the mean.

## Optional feature-isolation pipeline

Enable **Feature isolation · MLP with KAN process features and simulator** in
the KAN tab (Studio or Gradio), or set `"feature_isolation": true` in the
configuration. It is off by default and can run with no KAN models selected.

The pipeline adds `mlp_process_pure` and `mlp_process_tuned`. Both execute the
source-trained MLP release function using the exact same `simulate` implementation
as KAN, with the same capacity-scaled storage, liquid-input and PET features,
snow/evaporation/overflow equations and continuous weather-driven states. The
pure variant uses the source-median parameter prior. The tuned variant freezes
MLP weights and calibrates the same local coefficients (three in the standard
backbone, five with diversion enabled) with the same masks,
epochs, learning rate and initialization as `kan_tuned`.

When selected alongside standard KAN, this reuses the very teacher checkpoint
used for symbolic discovery, rather than fitting another teacher. Selecting
`kan_complex` adds `mlp_process_complex_pure` and `mlp_process_complex_tuned`,
using that profile's own teacher and prior. With only complex KAN selected,
only the complex process-MLP pair is added. All variants share the simulator
implementation, while each evolves its own recursive states from its release
predictions. No model reads another model's target states or observed discharge
as inputs.

Select the existing weather-window MLP as well to compare it with the process
MLP. This investigates the process-feature/simulator representation as a package;
it does not attribute changes separately to each individual feature or to memory.
Process-MLP width and source training follow the teacher settings, not the
weather-window MLP settings. The selected KAN results are unchanged by enabling
the pipeline. Model weights, source priors, feature definitions, profile pairing,
calibration metrics and daily states are included in the usual saved artifacts.
Running this pipeline without KAN does not require PyKAN.

## Optional capacity-limited diversion backbone

Enable **Capacity-limited diversion backbone · five local coefficients** in the
KAN tab (Studio or Gradio), or set `"diversion_enabled": true` in a configuration.
It is off by default. It applies to all selected KAN variants and the optional
process-MLP isolation pipeline; weather-window neural comparisons are unaffected.

The existing simulator first calculates generated runoff, including overflow.
It then partitions that runoff into gauge discharge and an explicit bypass:

```
Q_generated = overflow + retained_water * sigmoid(F(x) + local_offset)
D = min(diversion_fraction * Q_generated, diversion_capacity_mm_day)
Q_gauge = Q_generated - D
water_next = retained_water * (1 - fraction)
```

Both gauge discharge and diversion leave the water store. The conservation
diagnostic therefore includes both fluxes. Diversion acts on overflow as well as
reservoir release, never exceeds generated runoff or its daily capacity, and
does not create negative gauge discharge. At high flows, bypass is capped, so
additional generated runoff can pass the gauge.

Two additional basin-specific coefficients are fitted: `diversion_fraction`
(sigmoid-constrained to 0–1) and `diversion_capacity_mm_day` (nonnegative via
softplus, in catchment-equivalent mm/day). Together with capacity, melt factor
and runoff offset, adapted process models fit five coefficients. New source fits
initialize diversion fraction at 0.1 and capacity at 5 mm/day. These are fitting
initializations, not measured plant capacities. Target models use the median of
the five learned source raw coefficients; unadapted variants keep that prior.

Source teachers are trained with diversion from the outset against observed
gauge discharge. Validation checkpoint selection and recursive symbolic candidate
scoring also use that backbone. PyKAN still distils the three-input release
relationship; diversion is an explicit parameterized process, not a second
symbolic function. Source and target masks and the configured training/calibration
epochs and learning rate are unchanged. Selecting the option trains a new
teacher rather than retrofitting a saved standard-backbone equation.

KAN and process MLP reuse the corresponding teacher and five-parameter prior
when run together. They execute the identical diversion and storage equations.
Saved configuration, audit, equations and process-model fits identify the
backbone and parameter names. Daily prediction exports include `diversion_mm`
and `generated_runoff_mm`, in addition to `predicted_mm_day` (gauge discharge).
Standard process runs export zero diversion and their original runoff as
generated runoff; weather-window models export null for both diagnostics.
Older saved results remain viewable, and three- or five-element exported raw
parameter vectors reconstruct their respective parameter sets.

This represents effective water export that bypasses the gauge, not reservoir
dispatch, pumping or delayed returns. Discharge-only supervision cannot uniquely
identify actual diversion; coefficients can also compensate for forcing and
structural errors. Low-flow data may not identify diversion capacity when it
never binds. The new pathway permits the behavior but does not guarantee better
held-out metrics or convergence at the previous epoch settings.

## Optional kan_complex model

`kan_complex` is an additional locally calibrated symbolic variant, unchecked by
default. It discovers an independent equation per seed with an MLP process
teacher trained for `max(50, teacher_epochs)` epochs and
`max(24, teacher_width)` hidden units. It searches
`max(6, kan_candidates)` initializations and uses the symbolic library
`x`, `x^2`, `tanh`, `x^3`, `abs`. The added functions are supported by the
differentiable expression executor without introducing divisions or logarithms.

KAN hidden width, spline grid, fitting steps, sparsity, sample limits and formula
complexity limits retain the configured values. Source-validation checkpoint and
candidate selection, export checks and recursive simulation checks still apply.
The selected equation is frozen; each target budget fits the same local
coefficients as `kan_tuned`, using the same adaptation epochs and observations.

Selecting it alongside `kan_pure`/`kan_tuned` runs two independent discovery
profiles. Existing variants retain their original training and equation.
Saved equations identify their models and record effective teacher settings,
candidate count and symbolic library; teacher traces are stored separately.
Existing saved runs without these fields remain viewable.

This increases search and teacher training cost; improved accuracy is not
guaranteed. Keeping KAN size small reduces capacity but does not establish
robustness. Assess source-validation discharge performance, candidate conversion
errors, recursive stability and held-out target performance across seeds.

## Storage and learned flux

All water quantities are daily catchment-equivalent mm; temperature is Celsius.
Snowfall is precipitation below 0 °C. A bounded degree-day melt process transfers
snow into liquid input. Actual evaporation is bounded by PET and available water.
Water exceeding capacity is routed directly to overflow. Remaining water releases
a bounded fraction, predicted by the teacher or its symbolic approximation:

```
x = [previous_water / C, liquid_input / C, PET / C]
fraction = sigmoid(F(x) + local_offset)
Q = overflow + retained_water * fraction
water_next = retained_water * (1 - fraction)
snow_next = snow_previous + snowfall - melt
```

The water and snow stores start at zero and are spun up with weather alone.
Measured discharge is never used to initialize or update states. The implementation
records each day's mass-balance residual. Conservation comes from the explicit
model equations, not from an assumption that the learned symbolic relationship
must be physically correct.

The shared teacher is a small MLP that predicts a release-fraction logit.
Each training source also has three calibrated parameters, or five with diversion
enabled. Every source basin
contributes equal normalized loss, with its own training-only discharge scale.
Gradients are truncated every 90 days while simulated storage remains continuous.
Teacher checkpoints are selected using discharge errors on independent
source-validation basins, whose parameters are initialized from source medians.

## Source-only distillation

PyKAN receives teacher logits at source-training simulated states. Each source
contributes the same number of evenly spaced states, up to the configured limit.
Normalization is fitted on these states alone and then frozen. The three inputs
are dimensionless storage, liquid input and PET, each scaled by water capacity.

Candidate splines are fitted, pruned and converted with a small symbolic library
(`x`, `x²`, `tanh`). Symbolic expressions exceeding the operation budget or
disagreeing with the converted KAN are rejected. The exported SymPy expression
is executed directly through a restricted torch evaluator during adaptation and
simulation. It is not merely a label attached to a numerical KAN.

Candidates are selected using independent source-validation catchments: normalized
recursive discharge error against the teacher plus release-fraction MSE against
the teacher, with an operation penalty of `1e-6` per symbolic operation. Both
fraction and closed-loop discharge fidelity are exported, along with conversion
error and rejected-candidate reasons. No target catchment selects the teacher,
the equation, the normalization, or the initial parameter prior.

## Local calibration and comparisons

For each target and seed, the default monthly mask exposes only the earliest
available week in each training month. The legacy first-N policy instead uses
nested observation budgets. Hidden target discharge is excluded from the
fitting loss and normalization. The target validation labels are unused.
Full weather records still drive all simulated states.

Each adapted process model fits these three coefficients in the standard backbone:

| Coefficient | Bounds | Meaning |
|---|---|---|
| Water capacity | 10–1000 mm | Bucket storage capacity and input scaling |
| Melt factor | 0.1–10 mm/day/°C | Degree-day snowmelt |
| Runoff offset | −4 to 4 | Adjustment to the release-fraction logit |

With diversion enabled it also fits diversion fraction (0–1) and nonnegative
daily diversion capacity, giving five local coefficients.

Four methods share the same state equations and weather:

| Method | Shared relationship | Local fit |
|---|---|---|
| Symbolic transfer | Frozen KAN-derived expression | Three coefficients |
| Neural transfer | Frozen source teacher | Three coefficients |
| Local reservoir | Constant base release logit | Three coefficients, generic initialization |
| Symbolic unadapted | Frozen expression | None; source-median coefficients |

The symbolic and neural adaptations start from the same source-median prior.
Expression coefficients stay frozen; local parameters change the capacity-scaled
inputs and release offset. The unadapted result is repeated across budgets to
provide a common reference line.

All methods are evaluated on the same untouched target test period. The UI shows
RMSE learning curves by catchment and seed. Tables include NSE, bias, low/high-flow
RMSE, local parameter values, maximum daily conservation error and the fraction
of test states outside the source-training range. Low/high-flow thresholds are
Q10/Q90 estimated only from the allowed local calibration labels; comparisons
across budgets therefore use different extreme thresholds. Overall RMSE and NSE
use the same test observations across budgets.

## Artifacts and HTTP endpoints

The ZIP contains the complete report, configuration, executed expressions,
normalization, teacher weights, source and local coefficients, candidate diagnostics,
audit, metric CSV and daily test discharge/storage/evaporation/balance CSV.
It contains enough information to reconstruct the selected teacher and symbolic
model; preprocessing and initial raw coefficients are included.

Authenticated API routes use registered dataset IDs, not client filesystem paths:

- `GET /api/v1/case-studies/kan/defaults`: defaults and request schema.
- `POST /api/v1/case-studies/kan/coverage`: all-catchment date-aware availability;
  accepts empty cohorts and reports training availability without assigning roles.
- `POST /api/v1/case-studies/kan/validate`: cohorts and contiguous coverage check.
- `POST /api/v1/case-studies/kan`: queue a study using `{dataset_id, config}`.
- `GET /api/v1/case-studies/kan`: latest 100 study jobs, including saved results.
- Existing `/api/v1/jobs/{id}` and cancellation routes track execution.
- `GET /api/v1/jobs/{id}/result`: complete JSON report.
- `GET /api/v1/case-studies/kan/jobs/{id}/archive`: completed study ZIP.

## Interpretation and limits

The study supports both masked-data experiments and genuinely missing discharge
labels in CAMELS-CH files. Its dedicated loader preserves weather dates when
discharge is missing, without changing the regional loader's defaults. Calibration
uses only finite, nonnegative labels exposed by the selected monthly or legacy
first-N masking policy.
Source-validation and target test scoring require at least three valid labels.
Metrics report the actual scored day count. Predictions and fluxes include all
test dates, with null observations where unavailable. Weather must still be
complete and contiguous, including spin-up. Missing forcing days are rejected,
rather than silently compressed or interpolated.

Observed same-day meteorology drives continuous simulation: this is a weather-driven
hindcast, not an operational weather forecast. Water capacity, latent storage and
learned flux are not uniquely identifiable from discharge alone. A short calibration
period may not identify snowmelt or seasonal response. Three coefficients reduce
the adaptation burden but do not remove identifiability problems or negative
transfer between different hydrological regimes.

The teacher is process-oriented and deliberately separate from the existing
regional ensemble. An arbitrary sequence predictor does not expose identifiable
runoff fluxes that can simply be extracted. This study therefore tests a neural
process teacher with explicit, conserved states. Its symbolic approximation may
retain teacher errors, and its simple snow/evaporation modules omit many processes.
The source-range diagnostic flags extrapolation, but does not guarantee reliability.

Numerical conservation, symbolic execution and absence of data leakage are software
properties. A scientific claim of improved transfer still requires experiments
with multiple cohorts, calibration seasons, seeds and independent target basins.

## Retired regional mode

The former regional KAN residual-correction implementation and UI controls were
removed. New regional configurations accept only `physics.optimization_mode =
"none"`; an enabled legacy mode raises an explicit migration error. Old result
manifests and their recorded symbolic formulas remain readable. The Gradio adapter
retains constant internal positional slots so unrelated settings do not shift.
