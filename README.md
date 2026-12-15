# DeckTwin

Physics-guided prediction of service deflection and vertical bending frequency for a 3 m, fully bonded profiled steel–concrete strip. The reference dataset has 320 distinct designs. A controlled grid of 35 additional profiles isolates geometry and material effects. The code and data also cover nonlinear pressure ramps, vertical harmonic response, the sensitivity to longitudinal interface stiffness, and the influence of mesh changes on prediction intervals.

## Inputs, units and targets

`designs.csv` gives immutable structural identifiers, five physical inputs and the training, validation, calibration or test assignment. Profiles were sampled from the [public design input pool](https://github.com/tipu0003/DeckTwin/blob/4bdd654579e298ac86d767ad7e66a755b09d56e2/step1_doe.csv). The 320 identifiers are unique. No stored response from that input pool supplies a reference target. The reference analyses use explicit SOLID185 concrete meshes and SHELL181 steel sheets.

Lengths in the design table are in millimetres, concrete strength in MPa and computed frequencies in Hz. In the solver CSVs, `uz_m` is signed vertical displacement in metres, `reaction_N` is the upward reaction sum in newtons, and `nx,ny,nz` are mesh division counts. The learning and prediction tables express downward deflection as a positive value in mm. The nonlinear pressure data use Pa. The harmonic records contain the real and imaginary displacement in metres for a 1 Pa excitation.

## Reproduce the computations

Use Python 3.12 with the versions in `requirements.txt`. The supplied CSVs support all postprocessing and learning on a CPU without a solver licence. Native FE runs and native figure export additionally require Ansys Mechanical APDL 2026 R1 on Windows. The tested workstation used an i5-14500. Each MAPDL batch used two CPU threads and each learning worker used one. Run from a writable checkout. Solver working files go to the system temporary directory. Scripts write numerical outputs next to their source.

To regenerate finite-element outputs and native plots:

```text
python profile_fe.py reference
python profile_fe.py mesh
python profile_fe.py step
python profile_fe.py quality
python profile_fe.py fine_calibration
python profile_fe.py fine_confirmation
python profile_fe.py controlled
python response_cases.py load_path
python response_cases.py harmonic
python energy_check.py
python native_plots.py
```

To fit the models, reproduce the tables and generate scientific figures:

```text
python benchmark.py
python seed_check.py
python predict.py --export
python fine_intervals.py
python analysis_figures.py
python extended_analysis.py main
python extended_analysis.py controlled
python response_summaries.py
python label_budget.py
python study_figures.py
python native_panels.py
python verify.py
```

The publication graphics are in `figures/`. The original native exports in `native/` retain the MAPDL contour, numerical legend and software frame. The two figure-preparation scripts use these exports when the solver has not generated local copies. The predictor state in `residual_graph.npz` contains plain NumPy arrays, feature scaling, network weights and reference-mesh calibration scores. For example:

```text
python predict.py 68.574789 216.671617 118.090888 39.379032 1.2
```

The five arguments are rib height, pitch, overall depth, concrete strength and sheet thickness. The printed marginal intervals target the reference mesh.

## Numerical records

| Files | Contents |
|---|---|
| `reference.csv`, `mesh.csv`, `step.csv`, `quality.csv` | Reference labels, paired mesh checks, load-increment sensitivity and additional refinement of steep profiles |
| `fine_calibration.csv`, `fine_confirmation.csv`, `fine_intervals.csv` | Separate target-matched calibration and confirmation data and both sets of marginal intervals |
| `scores.csv`, `selection.csv`, `predictions.csv`, `seed_check.csv` | Comparative performance, candidate settings, row predictions and neural initialisation sensitivity |
| `mesh_comparison.csv`, `decision_metrics.csv`, `design_shift.csv` | Numerical transfer, design ranking and region-withheld tests |
| `controlled.csv`, `controlled_responses.csv`, `controlled_contrasts.csv` | Paired-grid FE solutions, model predictions and one-factor contrasts |
| `load_path.csv`, `path_events.csv`, `harmonic.csv`, `harmonic_peaks.csv` | Nonlinear pressure histories, displacement-limit and plastic-strain events, and complex harmonic response and peaks |
| `energy_check.csv`, `bond_sensitivity.csv` | Direct same-state energy checks and two-layer analytical interface-stiffness scenarios |
| `budget_results.csv`, `budget_picks.csv.gz` | Label-budget results for ten random initial pools and the selected training IDs |
| `solver_summary.csv` | Run-level error and warning counts, elapsed time and number of profiles or mesh/stepping configurations |

The nonlinear load at a 12 mm centre displacement is a service-limit index for the stated material and bond model. The structural calculations provide numerical targets. Physical prediction error requires specimen-matched observations.
