# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Breaking

- `str(gate)` is now a short label of a gate's name and qubits, e.g.
  `'X90(0)'` or `'CZ(0, 1)'` (with a subspace other than 'GE' in
  brackets, e.g. `'X90[EF](0)'`). It used to be the same as
  `repr(gate)`, which still shows the qubits, name, and matrix.
- GST results are labeled with qcal gate names instead of pyGSTi's:
  e.g. `'X90(0)'` instead of `'Gxpi2:0'`, `'CZ(0, 1)'` instead of
  `'Gcphase:0:1'`, `'I(0)'` instead of `'[]'` (the idle), and
  `'MCM(0)'` instead of `'Iz:0'` (with members `'MCM(0).p0'`,
  `'MCM(0).p1'`). This applies to every GST property keyed by gate
  (e.g. `diamond_norm`, `ptm`, `error_generator`), the 'Gate' level of
  `summary`, `error_budget`, and `error_generator_rates`, the saved
  CSVs, and the plots, so code that indexes them with pyGSTi labels
  must use the qcal labels instead. Gates that do not map to a single
  layer of qcal gates (e.g. pyGSTi's Cliffords 'Gc0', ...) keep their
  pyGSTi labels.

### Added

- Custom CB subsystems. `CB`'s `analyze_subsystems` now also takes a
  list of subsystems to analyze instead of the individual gate bodies,
  e.g. `analyze_subsystems=[(0, 1, 2, 3), 4]` to get the joint marginal
  infidelity of two CZ pairs and the infidelity of qubit 4 alone. The
  whole cycle is always analyzed as well. Each
  subsystem must be a union of whole gate bodies of the cycle (a
  `ValueError` is raised otherwise). One that spans several gates is
  named 'Subcycle' in `subsystem_summary` and the plots, e.g.
  'Subcycle(0, 1, 2, 3)'. As with `True`, this
  only reanalyzes the measured data and adds no circuits. Subsystems
  can also be added after the experiment has run, with
  `CB.add_subsystems(subsystems, plot=True)`, e.g.
  `cb.add_subsystems([(0, 1, 2, 3), (4,)])`, which re-analyzes the
  existing results, displays the updated summary table, and plots the
  new subsystems.
- GST error bars. `GST` (and `SimultaneousGST`, `SingleQubitGST`,
  `TwoQubitGST`, and `QuantumInstrumentGST`) take
  `error_bar_method='hessian'`, `'bootstrap'`, or
  `'parametric bootstrap'`, with `n_bootstrap` (default 30). With error
  bars, every gate and instrument metric (e.g.
  `diamond_norm[mode][gate]`) and the state-prep fidelity are `ufloat`s,
  and each PTM in `ptm` is an array of `ufloat`s, for every mode except
  'Target'. The `std_dev` of each is one standard deviation (1 sigma).
  Without error bars, they stay plain floats and arrays. The summary
  table and the PTM plots' hover text show the error bars as ± values.
  Hessian error bars are cheap and also
  appear in the saved HTML report, as 95% confidence intervals. The
  bootstrap methods refit GST to each resampled dataset, so they take
  about `n_bootstrap` times as long as a normal analysis. Refits whose
  fit did not converge (they explain their data worse than the original
  estimate does, which pyGSTi's CPTPLND fit occasionally produces) are
  discarded with a warning. As in pyGSTi, the remaining refits are
  gauge-optimized to the estimate before computing their spread, and are
  kept in `bootstrap_models`. Error bars are off by default.
- `GST.summary` (and `SimultaneousGST.summary`): a DataFrame of every
  gate metric (average gate infidelity, diamond norm, the eigenvalue
  metrics, entanglement infidelity, Jamiolkowski trace distance, and
  unitarity),
  with rows indexed by ('Mode', 'Gate'), plus an outer 'Qubits' level
  for `SimultaneousGST`. `plot()` displays it before the PTM plots,
  whose subplot titles now show only the gate name instead of its
  process infidelity and diamond norm. With `Settings.save_data`, it is
  saved as `summary.csv`, with each metric's value in a `<metric>`
  column and, with error bars, its error in a `<metric> Uncertainty`
  column (see `qcal.utils.split_ufloat_columns`).
- GST error generators. `GST.error_generator[mode][gate]` is the
  post-gate error generator `L = log(G T^-1)` of each estimated gate
  (pyGSTi's 'logGTi', so `G = exp(L) T`), in the 'pp' basis.
  `GST.error_generator_rates` projects it onto pyGSTi's elementary error
  generators (Blume-Kohout et al., PRX Quantum 3, 020335 (2022)):
  Hamiltonian ('H'), Pauli-stochastic ('S'), Pauli-correlation ('C'), and
  active ('A') rates. It is a DataFrame with one 'Rate' column and rows
  indexed by ('Mode', 'Gate', 'Type', 'Pauli'), e.g.
  `('CPTPLND', 'Gcphase:0:1', 'H', 'ZZ')`. With error bars, the rates of
  every fitted mode are `ufloat`s. `SimultaneousGST` stacks them with an
  outer 'Qubits' level. With `Settings.save_data`, they are saved as
  `error_generator_rates.csv`, with `Rate` and (with error bars)
  `Rate Uncertainty` columns.
- GST error budgets (Mądzik et al., Nature 601, 348 (2022),
  arXiv:2106.03082), using the error metrics of Blume-Kohout et al.,
  PRX Quantum 3, 020335 (2022) (arXiv:2103.01928). From all the error
  generator rates, with the J-probability `eps = sum s_P` and the
  J-amplitude `theta` (the norm of the error generator's Choi state
  outside the ideal state, which includes the H, C, and A rates;
  `theta = sqrt(sum h_P^2)` without C and A):
  - `GST.generator_infidelity`: `eps + theta^2`, to first order the
    entanglement infidelity (average-case error).
  - `GST.total_error`: `eps + theta`, which approximates the worst-case
    rate at which errors add up in any circuit. It can underestimate
    the diamond norm (e.g. for commuting coherent errors or amplitude
    damping); `diamond_norm` gives its exact value.
  - `GST.error_budget`: a DataFrame that breaks both down by error type
    ('H' Hamiltonian, 'S' stochastic, 'C+A' Pauli-correlation and
    active, e.g. the non-unital part of T1 decay) and by the qubits the
    errors act on (e.g. 'Q3', 'Q4', 'Q3Q4'), as in Fig. 3 of Mądzik et
    al., with rows indexed by ('Mode', 'Gate', 'Type', 'Support') and
    columns 'generator_infidelity' and 'total_error'. `theta` is split
    among the H and C+A rows in proportion to their squared amplitudes,
    so each gate's rows add up to its `generator_infidelity` and
    `total_error`. C and A are reported together because their
    amplitudes can cancel each other (H never interferes with them).

  All three have error bars when `error_bar_method` is set, and
  `SimultaneousGST` has them too. `generator_infidelity` and
  `total_error` are also new columns of `GST.summary`. With
  `Settings.save_data`, the budget is saved as `error_budget.csv`.

  `GST.plot_error_budget()` plots the budget as in Fig. 3a of the paper:
  for each fitted mode, one bar per gate stacked from the stochastic,
  Hamiltonian, and C+A contributions of each support up to its total error,
  with a thick solid line at its total error and a thick dashed line at
  its generator infidelity (with 1-sigma error bars, also shown in the
  interactive plot's hover text, if computed). `GST.plot()` now shows it
  between the summary table and the PTMs, and with `Settings.save_data`
  it is saved as `error_budget.png`, `.pdf`, and `.svg`.
- `GSTMode` and `ErrorBarMethod` (in
  `qcal.characterization.tomography.gst`): string enums for the `modes`
  and `error_bar_method` arguments of `GST`, `SimultaneousGST`,
  `SingleQubitGST`, `TwoQubitGST`, and `QuantumInstrumentGST` (only
  `modes`), e.g. `modes=[GSTMode.TARGET, GSTMode.CPTPLND]` and
  `error_bar_method=ErrorBarMethod.HESSIAN`. Plain strings still work,
  and members compare equal to their strings, so results can be indexed
  either way (`gst.models[GSTMode.CPTPLND]` is `gst.models['CPTPLND']`).
  `modes` also accepts a single mode, and any pyGSTi model
  parameterization that is not a member (e.g. 'H+s').
- `CB` uses the mid-circuit measurement (MCM) outcomes when benchmarking a
  cycle that contains MCMs, if the backend reports per-shot results for
  every circuit (`circuit.per_shot_results`, e.g. with
  `keep_per_shot_results=True`). This implements MCM cycle benchmarking
  (arXiv:2406.09299), so the reported process
  infidelity includes MCM assignment (misclassification) errors, which
  are otherwise invisible. No extra circuits are needed. It requires even
  circuit depths and Z-basis MCMs without feedforward, each measuring a
  qubit once per application, on qubits no other gate in the cycle acts
  on; otherwise, or without per-shot results, the analysis is unchanged.
  The decays that include the MCM outcomes are reported in
  `CB.pauli_decays`/`CB.pauli_fidelities` (and their subsystem
  counterparts) alongside the ordinary ones, keyed by `'<Pauli>:<mask>'`,
  e.g. `'IX:ZI'`, where the mask marks the measured qubits whose MCM
  outcomes are included; they are also plotted. The new
  `CB.uses_mcm_outcomes` reports whether the outcomes were used. The
  per-subsystem infidelities (`analyze_subsystems=True`) use the MCM
  outcomes as well.
- `Gate.is_identity`: whether a gate is the identity, up to global phase.
  Non-unitary operations (measurements, reset) are never the identity.
- With `Settings.save_data`, `CB` saves its summary table
  (`subsystem_summary`) as `CB_summary.csv`. Each infidelity is saved as
  a numeric value plus an `<column> Uncertainty` column (as fractions,
  not percentages), with NaN where an infidelity is unavailable.
- `qcal.utils.split_ufloat_columns(df)`: splits every column of a
  DataFrame that holds `ufloat`s into a numeric `<column>` value column
  and a `<column> Uncertainty` column (NaN for entries without an
  uncertainty). Use it to save tables of `ufloat`s to csv without losing
  precision. `qcal.math.utils.split_ufloat(x)` does the same for one
  value, returning `(value, error)`.
- `qcal.math.probability.project_to_simplex(p)`: the probability
  distribution closest to a real vector `p` in Euclidean distance,
  e.g. to fix estimated distributions with small negative entries.

### Changed

- GST's quantum-instrument entries in `diamond_norm` and
  `entanglement_infidelity` (e.g. `'MCM(0)'` in `QuantumInstrumentGST`)
  now use pyGSTi's dedicated instrument metrics: half of
  `instrument_diamonddist` and `instrument_infidelity`. Previously they
  compared the sum of the instrument's members (its measurement-averaged
  channel) to the target's, which ignores errors in how the outcomes are
  assigned, so the reported values change.
- qcal now requires pyGSTi >= 0.10.2 (previously >= 0.9.14.3). pyGSTi
  0.9.14.3 cannot write the GST HTML report with NumPy 2.4.
- GST checks its `modes` on construction: an unknown or repeated mode
  now raises a `ValueError` immediately, instead of failing in the
  middle of `analyze()`. `GST.modes` always holds plain strings, and
  `GST.error_bar_method` is an `ErrorBarMethod` (equal to the string it
  was given, e.g. `'hessian'`).
- QP readout correction (`qp_readout_correction`,
  `Results.apply_qp_readout_correction`, and `Results(...,
  rr_char_results=...)`) no longer runs out of memory or takes minutes
  for more than 20 qubits. For bitstrings longer than 20 bits it now
  performs a single global correction by default, since repeating it
  multiplied the memory and time used, and discards quasi-probabilities
  below 1e-5 rather than 1e-8, which barely changes the results for
  fewer than about 1e5 shots. `max_iterations` now defaults to `None`:
  10 for up to 20 qubits (as before) and 1 otherwise. `threshold` now
  defaults to 1e-5. Results for up to 20 qubits are unchanged.
- QP readout correction no longer warns that it did not converge when
  `max_iterations=1`, since a single correction was requested.
- `qp_readout_correction` uses much less memory and time for bitstrings
  longer than 20 bits: the inverse is applied to the data term by term,
  and block by block when correcting over partitions, instead of being
  constructed first. For example, 40 qubits with 2% readout errors
  (which requires partitions) previously ran out of memory and now take
  about a second at `threshold=1e-5`. Without `threshold`, the results
  are unchanged. With it, they are closer to the exact correction than
  before, e.g. about half the error at `threshold=1e-5`.

### Deprecated

### Removed

### Fixed

- CB no longer drops Pauli decays that measure exactly ±1 in every
  randomization (e.g. Paulis acting only on noiseless gates). Their
  spread across randomizations is 0, which left the fit without an
  uncertainty, so they were discarded and the reported (subsystem)
  infidelity was biased high, or the subsystem was missing entirely.
  Such a depth now gets the shot-noise standard error of its mean, and
  the decay is fit with an uncertainty. With a single randomization,
  a depth's uncertainty in `pauli_decays` is now `nan` (unknown)
  instead of 0, which also removes the `uncertainties` "std_dev==0"
  warnings.
- GST with `Settings.save_data` no longer crashes when pyGSTi fails to
  write its HTML report (e.g. pyGSTi 0.9.14.3 raises in
  `tools/rbtheory.py` with NumPy 2.4). The error is logged, and the
  results, PTMs, and summary are saved before the report is written.
- `QuantumInstrumentGST` works with pyGSTi 0.10, whose POVM effects are
  no longer arrays (constructing it raised an `AttributeError`).
- `CustomErrorModel.from_PTM` simulated the complex conjugate of the
  given channel, so every coherent (unitary) part of a PTM rotated in
  the wrong direction (e.g. the PTM of `exp(-i theta X)` was simulated
  as `exp(+i theta X)`). Pauli and other real-valued (e.g. depolarizing,
  amplitude-damping) channels were unaffected. Simulations with coherent
  errors from `from_PTM` now give different results.

### Security

## [8.0.0] - 2026-12-02

### Added

- Matrix-free measurement mitigation (M3) for confusion-matrix readout
  correction. `readout_correction` and `Results.apply_readout_correction`
  take a new `method` argument (`'auto'`, `'dense'`, or `'m3'`). M3 only
  corrects over the measured bitstrings, so its cost scales with the number
  of distinct measured bitstrings rather than 2^n, and it can correct
  results with 100+ qubits. It is approximate: it assigns no weight to
  bitstrings that were never measured. `distance` (default 3) limits the
  correction to bitstrings that differ in at most that many bits, and
  `tol` sets the tolerance of the linear solver. The default `'auto'`
  uses the exact dense correction for up to 20 qubits (2^20 possible
  bitstrings) and M3 above that, where the dense correction previously ran
  out of memory.
- `readout_correction` accepts a dictionary of bitstring -> count as well
  as a `Results` object, like `qp_readout_correction`.
- `ClassificationManager.merge(*managers)` and `cm1 + cm2` combine
  classification managers for different qubits into a single manager
  (e.g., to use classifiers calibrated in separate readout calibrations
  together). The classifiers are copied, so the original managers are not
  modified. Merging raises a `ValueError` if a qubit appears in more than
  one manager or if the managers have different `n_levels`.

### Changed

- Confusion-matrix readout correction (`readout_correction`,
  `Results.apply_readout_correction`, and `Results(...,
  confusion_matrix=...)`) applies each qubit's inverse confusion matrix
  one qubit at a time instead of building the full tensor-product inverse.
  This reduces the cost from O(d^2n) to O(n d^n) time and memory, so
  results with ~20 qubits can now be corrected in under a second. Corrected
  counts are unchanged.
- Quasi-probabilistic readout correction (`qp_readout_correction`,
  `Results.apply_qp_readout_correction`, `Results(...,
  rr_char_results=...)`, and the QPU's `rcorr_rr_results`) is much faster
  for up to 20 qubits. The correction is computed with Walsh-Hadamard transforms and is cached, so correcting many circuits with the same RR characterization computes it once. Results are unchanged, except that `threshold` is no longer
  used for up to 20 qubits (no quasi-probabilities are discarded), which
  can change corrected counts by a negligible amount. The non-convergence
  warning is logged once per RR characterization rather than per circuit.
  Bitstrings longer than 20 bits use the previous sparse algorithm.
- The saved matplotlib CB Pauli-decay figures (`CB_decays*.png/pdf/svg`)
  now place the legend outside the axes. Pauli strings longer than 9
  characters are abbreviated (e.g. `XYI...ZXY`), and when there are more
  decays than fit beside the plot (18 by default) the legend lists only
  the first and last half, separated by `⋮ (N more)`. Axis labels are
  15 pt, tick labels 12 pt, and legend text 10 pt. Long Pauli strings are likewise
  abbreviated in the
  x-axis labels of the saved `CB_infidelities*` figures. The interactive
  Plotly figures are unchanged.

### Removed

- The RPE `summary` table no longer includes the `<angle> Error (rad.)`
  columns; angle errors are reported in degrees only. Radian values are
  still available from `trusted_error_est`.

### Fixed

- CB Pauli decay fits are now weighted by the per-depth standard error
  of the mean over randomizations, and the fitted Pauli fidelity
  uncertainties are taken from those standard errors rather than from
  the fit residuals. Previously the uncertainties on Pauli fidelities,
  process fidelity/infidelity, and subsystem infidelities were
  underestimated with few circuit depths, and were zero with exactly
  two depths. If any depth has only one randomization, the fit falls
  back to the previous unweighted behavior and logs a warning.

## [7.0.1] - 2026-11-23

### Fixed

- Randomized readout in the pyQuil transpiler (`to_pyquil`/
  `transpile_circuit` with `randomized_readout=True`) only randomizes the
  qubits measured in the final Cycle, instead of every qubit in the
  circuit. Unmeasured qubits keep literal final-layer phases, or RC's own
  final-layer twirl when `randomized_compiling=True`, and get no
  `measurement_*` registers. Combining `rc_kwargs={'skip_final_layer':
  True}` with a partially measured circuit raises a `ValueError`

## [7.0.0] - 2026-11-20

### Breaking

- `ErrorModel.add_readout_noise` takes the confusion matrix first:
  `add_readout_noise(cmat, qudits=None)` instead of
  `add_readout_noise(qudit, cmat)`. Qudit labels other than integers or
  `'Q{n}'` raise a `ValueError` instead of being silently ignored
- `CircuitSet.load` returns a `CircuitSet` instead of a `pandas.DataFrame`.
  Files written by earlier versions of `CircuitSet.save` still load
- `CircuitSet.append` returns `None` instead of the underlying
  `pandas.DataFrame`
- `ErrorModel.confusion_matrix_for` and `ErrorModel.instrument_for` take
  an integer qudit (e.g. `0`) instead of a label (e.g. `'Q0'`)

### Added

- `ErrorModel.add_readout_noise` sets a default confusion matrix for all
  qudits when `qudits` is `None`, and accepts a list of qudits. Per-qudit
  matrices take priority over the default, which only applies to qudits of
  matching dimension
- `hellinger_fidelity`, `total_variation_distance`, `Results.fidelity` and
  `Results.tvd` accept a dictionary of bitstring -> count in place of a
  `Results` object
- `qcal.results.is_ideal(results)` reports whether a `Results` object holds
  an ideal distribution (at most one shot or non-integer counts), and
  `qcal.results.to_results(results)` converts a dictionary of counts to a
  `Results` object
- `qcal.results.majority_vote(results, idx=None, tie_break=None)` replaces
  each dit-string by its most common level and returns single-dit
  `Results`. Tied dit-strings are assigned to `tie_break`, or discarded
  with a warning
- `readout_correction` option for `CB`: runs a `RandomizedReadout`
  experiment on the cycle's qubits first (with `max(1024, n_shots)`
  shots), then divides each Pauli decay by
  the readout attenuation on that Pauli's qubits, so decays start near 1.
  The results are available from the new `readout_results` property.

### Changed

- `Emulator()` no longer loads the example config when `config` is
  `None`; the default readout noise applies to every measured qubit
  without one. Protocols which read from or write to the config still
  need one to be passed
- `add_active_reset` measures every qubit at once before branching on each
  result, instead of measuring and branching one qubit at a time

### Fixed

- `RandomizedReadout` no longer raises an `AssertionError` when saving data
  with `settings.save_data` enabled
- `add_active_reset` measures into dedicated `ro_reset{q}` registers instead
  of the circuit's `ro{q}` registers, which left sequencers holding
  conflicting values for `ro{q}` and caused jobs to be rejected
- `hellinger_fidelity`, `total_variation_distance`, `classical_entropy`,
  `Results.fidelity`, `Results.tvd` and `Results.entropy` no longer assign shot-noise uncertainty to ideal
  distributions, i.e. those with at most one shot or non-integer counts
  (e.g. probabilities such as `{'00': 0.5, '11': 0.5}`)
- Pauli conjugation (used by Cycle Benchmarking) no longer applies the
  tabulated Clifford to gates that share its name but not its matrix:
  `XY(t=0.5)` is conjugated by its actual unitary, and non-Clifford gates
  such as `XY(t=0.25)` or `CPhase(theta=0.5)` raise a `ValueError` instead
  of silently giving wrong CB signs. EF-subspace gates also raise
- `to_pyquil` with `circuit_for_loop=True` and `randomized_readout=True`
  raises a `ValueError` instead of an `UnboundLocalError`
- CB raises a `ValueError` for empty or non-positive `circuit_depths`,
  instead of a `ZeroDivisionError` or `NameError`
- CB with `analyze_subsystems=True` no longer pools a circuit's EV more
  than once when several decay Paulis measured from that circuit share a
  local pattern on a subsystem, which made subsystem error bars too small
- Randomized compiling and randomized readout in the PyQuil transpiler
  raise a `ValueError` when a qubit has more than 3 `Rz`/`VirtualZ` gates
  in one randomized layer, instead of silently overwriting the next
  layer's phases (randomized compiling) or raising an `IndexError`
  (randomized readout)

## [6.0.0] - 2026-11-06

### Breaking

- `optuna`/`optunahub` as a qcal dependency
- `plot_error_rates` takes a single dict mapping qubit labels to `ufloat`
  error rates, instead of separate `error_rates` and `uncertainties` dicts
- Renamed the `noise_model` argument and property of
  `DensityMatrixSimulator` to `error_model`
- Renamed the `step()` method of the `Adam`, `CMA`, `LQG`, and `LQR`
  optimizers to `ask()`
- `Calibration` and `Characterize` are abstract base classes: subclasses
  must implement `analyze()` and `generate_circuits()`

### Added

- `Circuit.prepare()` method to prepend a cycle which prepares a Pauli
  eigenstate. Accepts a Pauli string (e.g. 'XYZ') or a sequence of
  optionally signed Paulis (e.g. ['-X', 'Y', '-Z']) to prepare -1
  eigenstates
- `prep_rotation` accepts signed Paulis ('+X', '-X', '-Y', '-Z', etc.)
  to prepare -1 eigenstates
- The PyQuil transpiler's default gate mapper supports `SX` and `SY`
  (transpiled the same as `X90` and `Y90`), and `H` (transpiled as Z
  followed by `Y90`)
- `unitary` property for `Circuit` and `Cycle` classes
- `draw_circuit` colors the markers of parallel multi-qubit gates in the
  same cycle distinctly, so gates with overlapping lines can be told apart
- Native Cycle Benchmarking (CB) implementation
- Randomized compiling (RC) support for the PyQuil transpiler, via
  `pyquil._qpu.randomized_compiling`. Single-qubit gates in randomized
  layers must be compiled to ZXZXZ form (`Rz`/`VirtualZ` and `X90`/`SX`);
  other gates there (e.g. `SY`, `H`, `Y90`) raise a `ValueError`
- Randomized readout: twirl the final pre-measurement single-qubit
  gates, usable independently or alongside randomized compiling
- `cycle_replacement` and `cycles_to_defcircuits` can be combined with
  randomized compiling and randomized readout in the PyQuil transpiler.
  Cycles of X90/SX pulses, two-qubit gates, mid-circuit measurements, or
  terminal measurements can be replaced with DEFCIRCUITs; replacing a
  randomized cycle containing an `Rz`/`VirtualZ` raises a `ValueError`,
  and `cycles_to_defcircuits` leaves such cycles as literal gates
- `decompose_to_zxzxz` parameter for Cycle Benchmarking circuit
  generation
- `RandomizedReadout.fidelity` property: the all-zero state probability
  as a `ufloat` with binomial standard error
- `pauli_to_cycle` utility to convert a Pauli string into a `Circuit`,
  with ZXZXZ decomposition and caching
- `local_pauli_options` and `sample_distinct_n_qubit_paulis` in
  `qcal.benchmarking.utils`, for sampling distinct non-identity Paulis
  (restricted to Z/I on measured qubits) without enumerating all
  4^n Paulis
- `conjugate_pauli` utilities for efficiently tracking Pauli operator
  transformations under conjugation by Clifford gates, cycles, and
  circuits
- `draw_qpu_heatmap` for plotting variable lattice-based values
- `qp_readout_correction` for applying quasi-probabilistic readout correction
- Post-processing of ragged measurement results, where qubits in a circuit
  are measured a different number of times (e.g. ancillas measured
  mid-circuit every round, but data qubits only at the end), via the
  `measurement_cycles` argument of `PostProcessor` and
  `construct_dataframes`
- `circuit_measurement_cycles` utility to find which read of each qubit is
  made in each measurement cycle of a circuit
- `PerShotResults` class for storing the per-shot outcomes of every
  measurement cycle of a circuit (e.g. for decoding), with
  `measurement_record()` and `cycle_results` DataFrame views indexed by the
  original shot numbers
- `PostProcessor.per_shot_results`, and a `Circuit.per_shot_results`
  property (with a setter) for recording the per-shot outcomes of a circuit
- `keep_per_shot_results` argument of `QPU` for keeping the per-shot
  outcomes of every measurement cycle in each circuit's `per_shot_results`
  (defaults to False, since they can be large)
- `aggregate` argument of `PostProcessor` for the pass that aggregates
  per-shot outcomes into counts (defaults to `compute_counts`)
- `OptunaHub` optimizer for using any OptunaHub sampler with `Optimize`
- `global_min` argument of `Optimize` to choose the optimal parameters of
  all qubit labels jointly, from the iteration with the smallest combined
  loss, along with the `opt_loss_global` property
- `Results.expectation_value(idx)` for the expectation value of a Z-type
  Pauli on a subset of the bitstring indices (same convention as
  `marginalize`)
- `Results.post_select(levels)` to discard bitstrings containing levels
  other than those given (by default, leaked states)
- `Results.subsample(n_shots, seed)` to randomly subsample shots without
  replacement from the current (e.g. readout-corrected) counts

### Changed

- CZ tomography-based calibrations, `LocalPhases`, and `SpectatorPhase`
  now use true Y90 rotations where Y90 was intended (previously Y-90).
  Fitted values are unchanged; the raw `C0_Y`/`C1_Y` populations are
  inverted (P -> 1 - P)
- Single-qubit `Phase` calibration (`gate='X90'`) now uses true Y180 and
  Y90 rotations (previously Y-180 and Y-90). The calibrated phase is
  unchanged; the slopes of the `Y180_X90` and `X180_Y90` traces are
  swapped
- Deferred `Results` DataFrame initialization until first access, to
  avoid unnecessary DataFrame construction for transient results
- Optimized circuit plotting for large circuits by omitting per-gate
  text labels and matrix hover-text details above a node-count
  threshold
- Replaced storing values and their errors in dictionaries with ufloats.
- `PostProcessor` runs per-shot `passes` first, then `aggregate`. An
  aggregation pass at the end of `passes` is moved to `aggregate` for
  backwards compatibility; one elsewhere in `passes` raises a `ValueError`
- `QuantumInstrumentGST` passes `compute_conditional_counts` to
  `PostProcessor` as `aggregate` rather than as the last of its `passes`
- `QPU` raises a `ValueError` instead of an `AssertionError` for an
  unsupported `n_levels`
- `Optimize.run()` only saves the config when
  `settings.Settings.save_data` is enabled
- `Results.ev` raises a `ValueError` for empty results or non-binary (e.g.
  leaked) bitstrings, instead of a `ZeroDivisionError` or counting leaked
  outcomes as +1
- The `Emulator` stores each circuit's final simulated state object in a
  `'state'` column, instead of a pretty-printed string in a `'states'`
  column; call `.pretty_print()` on an entry for a readable string
- `Gate` equality and hashing include the gate's matrix, so generic gates
  (e.g. from `merge_gates`) with different unitaries are no longer equal
- CB samples exactly `n_decays` distinct, non-identity Pauli decays, using
  all of them when `n_decays` is at least the number available

### Removed

- `reciprocal_uncertainty`, `uncertainty_of_exp`, `uncertainty_of_product`,
  and `uncertainty_of_sum` from `qcal.math.utils`; use `ufloat` instead

### Fixed

- PyQuil transpiler: `Y90` was transpiled as Y-90, and `SYdag` as Y90.
  The RZ signs in `add_Y90` are now correct, which also fixes `SYdag`
- QubiC transpiler: `Y90` was transpiled as Y-90 (its virtual Z phases
  had the opposite sign from how `Rz` is transpiled)
- `JAZZ` (ZZ phase estimation) now reports the physical sign of the ZZ
  rate (`ZZ = E11 - E10 - E01 + E00`). With a correct `Y90`, it
  previously reported the opposite sign; ZZ values measured before the
  `Y90` fix (on PyQuil or QubiC backends) had the correct sign by
  accident
- CZ `AmpFreqSweep` computed the conditionality from the `C0_X` circuits
  in place of the `C1_Y` circuits
- CB analysis no longer fails on 3-level (leakage) readout: Pauli
  expectation values are post-selected on unleaked outcomes on each Pauli's
  support
- Parity oscillation (GHZ fidelity) analysis no longer fails on 3-level
  readout: leaked shots contribute zero to the parity, instead of +1

- PyQuil transpiler internal variable name bug
- `DensityMatrixSimulator` returning negative probabilities
- DataFrame concat warning for `config.coherence_times`
- Circuit plotting bug when `MCM` is interpreted as a multi-qubit gate
- `compute_conditional_counts` not relabeling mid-circuit measurement
  outcomes of 2 and 3 (e.g. leakage) as `p2` and `p3`
- Pauli conjugation and CB depth checks returning cached results for a
  different merged gate or cycle on the same qubits
- CB expected signs for cycles whose Pauli conjugation is not an
  involution (e.g. S followed by H, which maps X → Y → Z)
- CB keeping an all-identity Pauli in its decays
- `conjugate_pauli` accepting some non-Clifford gates instead of raising a
  `ValueError`
- `Results.plot` failing with plotly 6
- `readout_correction` truncating instead of rounding corrected counts,
  and skipping results that do not contain every level
- `readout_correction` raising a shape error when the results contain a
  level outside of the confusion matrices (e.g. a leaked '2' with 2x2
  matrices); it now logs a warning and returns the results uncorrected
- `RandomizedReadout.results` raising before the experiment is run
- `format_gate_text` ignoring `include_matrix`, so large circuit plots
  still included gate matrices in their hover text
- `draw_qpu_heatmap` node hover text showing the figure title instead of
  `cbar_label`
- `draw_circuit` showing the same hover text for different merged gates on
  the same qubits
- `Gate` equality raising `ValueError` for gates with array-valued params
  (e.g. `H(0) == H(0)`)
- PyQuil transpiler raising for phase gates outside the final layer with
  randomized readout and `cycles_to_defcircuits`

## [5.0.0] - 2026-11-03

### Breaking

- Renamed `QPU.run()`'s `save` kwarg to `auto_save` for clarity
- `Transpiler.transpile()` is now an abstract method (`Transpiler` is an
  `ABC`); the base class and any subclass that doesn't override it can no
  longer be instantiated

### Added

- Comprehensive unit tests

### Changed

- Default plotting in MCB to plotly
- Moved `plot_error_rates` to `qcal/plotting/error_rates.py`

### Removed

- Removed `qcal/characterization/tomography/analysis.py`
- Removed empty, unused `qcal/sequence/sequencer.py`

### Fixed

- `cosine_square()` crashing with a `ZeroDivisionError` for `ramp_fraction=0.0`,
  and silently returning a pulse of the wrong length for `-0.5 <
  ramp_fraction < 0`; a negative `ramp_fraction` (or one `> 0.5`) now
  consistently produces a one-sided ramp
- `XX_N()` partitioning qubits into "even"/"odd" by their position in the
  input list instead of by qubit label parity (unlike `XY_N()`), so e.g.
  `XX_N([1, 3], ...)` incorrectly syncopated two same-parity qubits
- `QPU.acquire()` racing against the next batch's `generate_sequence()` when
  running with `jit=True`, which could overwrite `self._sequence` before
  `acquire()` read it; `acquire()` now reads a race-safe `active_sequence`
  snapshot instead
- `QPU._initialize()` silently overwriting the `exp_id` (and orphaning the
  save folder) that GST/CRB/MCB protocols set up before calling `qpu.run()`;
  added `DataMananger.reserve_exp_id()` so those protocols can protect their
  `exp_id` from the next `generate_exp_id()` call
- `GateMapper.call()` treating a `str` result as a generic `Iterable` and
  crashing with a confusing `AttributeError` instead of the intended
  `TypeError` for an unsupported gate-function return type
- `Config.hardware` crashing (or silently returning an empty table) for any
  config, due to using `pd.DataFrame.from_dict(orient='index')` on a dict of
  opaque values instead of table rows
- `pygsti_pspec()` dropping a two-qubit gate's availability whenever the
  config declared that qubit pair in descending order (e.g. a ring
  topology's wraparound edge `(7, 0)`), since it only matched ascending
  qubit-pair tuples
- `Phase(gate='X', relative_phase=True)` crashing by indexing into the
  first character of the (string, not list) param path; `Phase(gate='X')`'s
  default param path also pointed at a pulse segment that doesn't exist for
  single-segment X pulses, crashing `final()`
- `update_clifford_labels()` crashing on any single-qubit Clifford layer,
  since a pyGSTi `Label` with exactly one component collapses to a form
  whose direct iteration yields raw tuple fields instead of sub-`Label`s
- `TruthTable.analyze()` silently returning an all-zero truth table (no
  error) when `qubits` is a strict superset of `circuit.qubits` (e.g. an
  untouched ancilla included only for state preparation), because it
  marginalized away those extra qubits before looking up the (differently-
  shaped) `self._states` keys

## [4.0.1] - 2026-09-18

### Fixed

- RPE analysis raising a KeyError when encountering zero counts

## [4.0.0] - 2026-09-04

### Breaking

- Added rigetti-quax as a dependency
- Rename `qcal.gate module` to `qcal.gates`
- Rename `Examples` to `examples` and `Tutorials` to `tutorials`

### Added

- `StateVectorSimulator` for simulating ideal circuit outputs
- `DensityMatrixSimulator` for simulating noisy circuits
- Error models module for building error models for simulation
- Single- and two-qutrit gates
- Emulator backend for emulating experiments
- Simulation and Emulation example notebooks

### Changed

- gate.unitary embeds a subspace unitary in qutrit dimension if subspace='EF'

### Fixed

- `circuit.draw()` didn't correctly draw qudit gates
- `plot_mock_sequence` not handling qudits correctly

## [3.2.0] - 2026-08-17

### Added

- `barrier_between_cycles` flag on the QubiC transpilation path
  (`to_qubic()`, `Transpiler`, `QubicQPU`). Defaults to True (unchanged
  behavior). When False, no automatic barriers are inserted between
  cycles: only explicit Barrier objects synchronize qubits, enabling
  desynchronized per-qubit execution (e.g. concurrent measurements with
  per-qubit randomized delays)

## [3.1.1] - 2026-06-15

### Fixed

- Bug: qc.__file__ is None when importing qcal as qc; changed to __file__
- Bug: QuantumInstrumentGST failing when the circuit depth [1] is written as a tuple
- Include default_experiments in pyproject.toml when installing via pip

## [3.1.0] - 2026-06-12

### Added

- Default single- and two-qubit CRB experiment designs
- Default single- and two-qubit GST experiment designs

## [3.0.0] - 2026-06-12

### Breaking

- Changed calculate_cz_frequency to calculate_parametric_cz_frequency

### Added

- Twirled RPE for ZZ phase estimation

### Changed

- JAZZ can measure static and driven ZZs in full qutrit space
- Default ploly save option to png
- Automatically map characterization methods to 0 for EF subspace experimentas by default

## [2.0.0] - 2026-06-12

### Breaking

- Change dynamical decoupling XY name to XY_N

### Added

- Circuit for-loops for pyquil
- Automatic leakage analysis for CRB
- plot_mock_sequence for psuedo-visualization of pulse sequence of circuits
- Fit for decaying cosine with exponential baseline
- __eq__ for Gate, Cycle, Circuit, and CircuitSet
- PyQuil cycles_to_defcircuits kwarg in transpilation
- XX-type (CPMG) dynamical decoupling sequencies
- Make simultaneous DD sequences syncopated for canceling ZZ
- PyQuil helper function for adding DD sequences during targeted operations
- Excited State Promotion (ESP) for PyQuil programs
- Active reset for PyQuil programs
- cycle_replacement option for custom DEFCIRCUIT names in PyQuil transpilation

### Changed

- uncertainty_of_product to account for correlations using the covariance
- T2* EF fit to decaying cosine with exponential baseline
- Default time spacing for coherence measurements to exponential
- Declare individual classical registers for qubit measurements
- 2Q gate definitions now accept either Gate((0, 1)) or Gate(0, 1)

### Removed

### Fixed

- length -> time in example config
- Circuit generation bug for simultaneous single-qubit GST on two qubits

## [1.2.0] - 2026-05-13

### Added

- Expand pyGSTi transpilers to support single-qubit Cliffords
- pyGSTi Pauli generation and measurement grouping utilities
- pyGSTi Pauli randomization for Clifford circuits
- Mirror circuit benchmarking

### Fixed

- Post-processing results for different depth circs

## [1.1.1] - 2026-04-24

### Fixed

- Remove [skip ci] and use the actor check instead

## [1.1.0] - 2026-04-24

### Added

- Just-in-time (JIT) compilation & transpilation in QPU for faster measurements

## [1.0.6] - 2026-03-27

### Added

- pyGSTi support for iSWAP gates

## [1.0.5] - 2026-03-24

### Changed

- Settings default save_data to False

### Fixed

- Frequency plotting now properly handles empty frequency ranges

## [1.0.4] - 2026-03-23

### Changed

- IPython version requirement updated to support older versions
- Faster ReadoutCalibration plotting

### Fixed

- Delay insertion in pyquil programs

## [1.0.3] - 2026-03-19

### Added

- CircuitSet indexing with slices
- Pyquil transpiler support for subspace parameter

### Changed

- save_to_pickle checks for .pkl extension in filename

## [1.0.2] - 2026-03-17

### Added

- Exponential fit with arbitrary base
- Native compiler
- Optional params for single-qubit Amplitude and Frequency calibration
- Pyquil utils for setting parameters in defcals

### Changed

- CRB refactor: plotly plotting, error rate calculation, and faster circuit generation
- BQSKit refactor: parallel compilation and better error handling
- Release script: updated to handle version bumping and changelog updates

### Fixed

- config does not display native gates if 'pulse' is not specified

## [1.0.1] - 2026-03-09

### Added

- Vendored pyRPE dependency

### Removed

- External dependency on pyRPE (not supported on pypi)

## [1.0.0] - 2026-03-06

This release makes pyGSTi and pyRPE dependencies for qcal. It also includes 
support for running pyquil circuits, as well as GST for quantum instruments.

### Added

- GST modes kwarg for optional model fitting
- GST plotting for easier visualization of results
- GST properties for easier access to results
- GST for quantum instruments
- mcm_results property for Circuit object
- qcal -> pyquil transpiler
- PostProcessor class for better handling of post-processing results with optional passes
- Simultaneous GST
- Circuit.join() method for easily joining multiple circuits along cycle number

### Changed

- Updated dependencies (added pygsti and pyrpe)
- RPE, CRB, & GST no longer requires saving to disk

## [0.0.3] - 2025-12-09

This release includes some minor changes and additions, as well as a generic
workflow Directed Acyclical Graph (DAG) for calibration workflows. It also
includes a new section for Example configs and tutorials (in the form of
jupyter notebooks).

### Added

- Workflow DAG
- Generic plotter for error rates for randomized benchmarks
- Super Guassian pulse envelope
- Empty layer to GateMapper in PyGSTiTranspiler
- save_raw_data will save all classified reads in circuits dataframe for qubic
post-processing
- Save GST results object as a pkl file
- examples: config and tutorials

### Changed

- Flexible number of params for CZ gate amplitude calibration
- Default single-qubit GST to smq1Q_XYI (instead of smq1Q_XY)

### Fixed

- Added missing dimension for ZZ coupling in JAZZ
- 'length' -> 'time' in DD XY
- pygsti transpile bug for parallel gate layer
- pygsti dataset post-processing issue with transpiled circuits
- Node adjacency bug in DAG plotting

## [0.0.2] - 2025-11-05

### Added

- Copyright notice
- License agreement

## [0.0.1] - 2025-10-28

### Added

- Initial release
- Basic gate calibration framework
- Single- and two-qubit characterization tools
- Single- and two-qubit benchmarking methods
- Advanced compilation tools

[Unreleased]: https://github.com/akelhashim/qcal/compare/v8.0.0...HEAD
[8.0.0]: https://github.com/akelhashim/qcal/releases/tag/v8.0.0
[7.0.1]: https://github.com/akelhashim/qcal/releases/tag/v7.0.1
[7.0.0]: https://github.com/akelhashim/qcal/releases/tag/v7.0.0
[6.0.0]: https://github.com/akelhashim/qcal/releases/tag/v6.0.0
[5.0.0]: https://github.com/akelhashim/qcal/releases/tag/v5.0.0
[4.0.1]: https://github.com/akelhashim/qcal/releases/tag/v4.0.1
[4.0.0]: https://github.com/akelhashim/qcal/releases/tag/v4.0.0
[3.2.0]: https://github.com/akelhashim/qcal/releases/tag/v3.2.0
[3.1.1]: https://github.com/akelhashim/qcal/releases/tag/v3.1.1
[3.1.0]: https://github.com/akelhashim/qcal/releases/tag/v3.1.0
[3.0.0]: https://github.com/akelhashim/qcal/releases/tag/v3.0.0
[2.0.0]: https://github.com/akelhashim/qcal/releases/tag/v2.0.0
[1.2.0]: https://github.com/akelhashim/qcal/releases/tag/v1.2.0
[1.1.1]: https://github.com/akelhashim/qcal/releases/tag/v1.1.1
[1.1.0]: https://github.com/akelhashim/qcal/releases/tag/v1.1.0
[1.0.6]: https://github.com/akelhashim/qcal/releases/tag/v1.0.6
[1.0.5]: https://github.com/akelhashim/qcal/releases/tag/v1.0.5
[1.0.4]: https://github.com/akelhashim/qcal/releases/tag/v1.0.4
[1.0.3]: https://github.com/akelhashim/qcal/releases/tag/v1.0.3
[1.0.2]: https://github.com/akelhashim/qcal/releases/tag/v1.0.2
[1.0.1]: https://github.com/akelhashim/qcal/releases/tag/v1.0.1
[1.0.0]: https://github.com/akelhashim/qcal/releases/tag/v1.0.0
[0.0.3]: https://github.com/akelhashim/qcal/releases/tag/v0.0.3
[0.0.2]: https://github.com/akelhashim/qcal/releases/tag/v0.0.2
[0.0.1]: https://github.com/akelhashim/qcal/releases/tag/v0.0.1
