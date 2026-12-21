REPRODUCING THE FATIGUE ANALYSIS

Cycle retention and simulation allocation for fatigue assessment of a lattice–tubular wind turbine tower

Project repository for peer review

https://github.com/persistence2022/3-code-and-data.git

Getting started

Use MATLAB R2024b with Statistics and Machine Learning Toolbox, Optimization Toolbox and Signal Processing Toolbox. The analysis scripts use 64-bit Python 3.12 with the packages listed in requirements.txt. The plotting dependencies are listed separately in ../Figures/Source/requirements.txt. Install the dependencies in a separate environment from a terminal in this directory.

    python -m pip install -r requirements.txt

In MATLAB, open this directory and run the following two commands in sequence.

    run_study('check', 'python')
    run_study('smoke', 'python')

If MATLAB uses a different Python installation, pass the full path to the intended executable as the second argument. Each invocation creates a new directory in the system temporary folder. To choose the output location, pass the path to a new directory outside this package as the third argument. Keep the output directories of different invocations separate.

Derived/Damage_Labels.xlsx supplies the calculated fatigue damage for each response channel over each simulation. The statistical models predict these values or their rates. The rainflow routines compute cycle descriptors from the tower moment histories in N m. Derived/HistoryIndex.csv identifies each source record. Derived/ResponseChannels.csv defines the 63 channels. Derived/DamageCellMap.csv connects every modeled response to a workbook cell, a moment history and a block of counted cycles. See DATA_GUIDE.txt for the fatigue calculation, a worked example and the links to the equations, figures and tables.

Study design

The tower analysis uses 56 environmental conditions and six realizations per condition. Each of the 336 simulations yields 42 bending responses and 21 torsional responses. The six additional startup and shutdown records enter the load-processing checks. All realizations of a condition stay together during cross-validation.

The spectrum regressions (H1 in the file names) use descriptors of a simulated load history. The sampling comparisons (H2) allocate a fixed number of simulations to more conditions or more realizations per condition. The spatial models (H3) separate the error in the mean log damage across channels of a load component from the error in the spatial profile. The main spectrum and sampling comparisons use the same condition partitions P1 and P2. The spatial models use their own three partitions. The speed comparison holds out all conditions at one speed in turn. Further tests keep all conditions with the same set of six source realization identifiers together. These tests refit the models. Table S37 separately holds predictions fixed and omits a group from scoring.

A separate test uses public tower-base damage-equivalent loads for a 10 MW turbine. Each configuration has 50 environmental conditions with 300 realizations per condition. Raw/External contains the two public test files. The dataset and its license are described in Code/External/THIRD_PARTY_NOTICES.txt.

Run modes

    run_study('check', 'python')

Evaluate the stress transfer and Goodman examples for all three member families. Reconstruct the workbook and channel maps and compare them with the supplied files. Check input identifiers, condition assignments, damage rates, 4,704 spectra and the decomposition of the log errors. Reconstruct the public load arrays and the schedules of records selected for each design. The other modes start with these checks as well.

    run_study('smoke', 'python')

Exercise the six environmental baselines in the first fold, the first set of spectrum fits with both normalizations, the four moment regressions across both partitions, the first spatial fold, one paired allocation task, one external task and ten load records. The Python routines check the predictions, covariance terms and transformations.

    run_study('cycle', 'python')

Compute the disjoint contributions of the largest and remaining cycles at 1%, 5% and 10% of the equivalent count. Fit the 14 regressions for the partial-moment comparison under two condition partitions and a separate partition by speed. Compute paired contrasts, predictor ranges and the intercept decomposition. Independently integrate the ranges in ascending order and reconstruct all predictions by singular value decomposition or the unit-slope relation. Fit six additional regressions with separate intercepts for each design load case (DLC). Independently reconstruct their predictions after subtracting the group means estimated in each training fold. This mode reproduces panels (g) to (i) of Fig. 7, Figs. S11 to S13, Tables S27 to S33 and S35, and Eqs. (S21) to (S23) and (S25). The joint regression tests how much each of the large-cycle share and the fifth moment adds to the other. It includes the analysis of local slopes described below.

    run_study('range', 'python')

To examine the low-wind extrapolation separately, fit six regressions in each of the 12 folds defined by wind speed. This mode uses the supplied cycle-model fits as controls. Each fit gives the derivative with respect to log range at each test response. For a range below the station minimum, the prediction is also evaluated at that minimum while the other inputs are held fixed. Python independently selects all penalties and reconstructs the derivatives with a complex step. The same calculation is included in the cycle, supplement and full modes, using their newly fitted controls.

    run_study('sensitivity_pilot', 'python')

Read the example load history in Fig. 1 and rebuild the source groups and sampling plans. Fit the eight rate regressions and repeat the fits after removing the training means within each load case. Compare fitted and fixed slopes, resolve errors by channel family and quantify the error at the leading channel. Recompute the spatial error decomposition and ranking. Fit two training sets for each of the three allocation schemes, with 63 independent channel models per set.

    run_study('validation_tables', 'python')

Repeat the calculations for spectra, spatial errors and sampling plans. Match the schedules to the supplied training and test records. Use the independent Gaussian process (GP) scores in Results/Validation to reconstruct Table 6 and Tables S39 and S40. This mode skips the GP fits and enumerates the full paired bootstrap distribution over groups. It also reproduces the analyses for Tables S41 to S44 and the data for Figs. S14 to S18. The outputs go to Validation in a new directory. See FIGURE_GUIDE.txt to regenerate the figures.

    run_study('sensitivity', 'python')

Run the same analysis and refit the independent GP on all 2,040 training sets. Each set has 63 channels. The 600 condition-based fits per channel and the 600 fits per channel in fivefold tests by group use two partitions. The 840 fits per channel with one source group held out use 14 folds. Results/Validation is the reference for these calculations. Table S38 uses the full 56-condition scores from Results/Allocation. See the equations and output columns in DATA_GUIDE.txt.

    run_study('full', 'python')

Run the sensitivity analysis, the spectrum and partial moment fits, the moment regressions and the spatial analysis. Run all 60 paired allocation tasks, fit the external models and repeat their optimization from two further starting points. The spatial comparison uses the supplied predictions in Derived/ShapeInputs. This mode checks ten load records. The commands below regenerate the complete rainflow counts, reference predictions and supplementary calculations separately.

    run_study('rainflow', 'python')

Count cycles in 4,788 moment histories from all 342 simulations with MATLAB rainflow and an independent three-point implementation.

    run_study('baselines', 'python')

Fit the six environmental models for three partitions using the recorded inner and outer folds. Compare each prediction with the supplied response-channel estimates. Summarize the six environmental predictors on the same held-out simulations, with paired intervals for differences from the shared Gaussian process of selected rank (Table S34).

    run_study('summaries', 'python')

Reconstruct the paired comparisons from the supplied channel predictions. SourceGroups in the output directory gives the paired comparisons after omitting the conditions associated with each set of six source identifiers from the scores (Section S15, Table S37). This mode also calculates the ranks of the channels and measures how often the ranking learned from the training set recovers the channels with the highest calculated damage. The output tables in DesignStatistics include the gains on both damage scales, the contributions of the load cases and the 95% paired intervals. ConditionInfluence.csv in DesignStatistics gives the changes in distance and error at each condition, together with the effect of leaving each condition out of the score (Table S36). AssessmentTables contains the summary of paired designs, the frequencies of the leading channels and the contributions of amplitude and profile errors.

    run_study('allocation_reference', 'python')

Recreate the independent Gaussian process, the shared Gaussian process with rank selected by cross-validation and the interpolation model. Compare the sampling designs both with and without matching the low-wind conditions. This mode runs the same calculations as summaries using the newly fitted predictions.

    run_study('supplement', 'python')

Calculate the distributions of range, cycle rate and shape, partial associations, signed contributions to variance and the full set of partial-moment comparisons. Run 14 transfer checks and 16 boundary cases. Enumerate samples from the six realizations and calculate how the test groups contribute to prediction error.

To reproduce every analysis, run check, smoke, cycle, full, rainflow, baselines, allocation_reference and supplement. Use sensitivity_pilot for a short test of the group fits. The range, summaries and validation_tables modes repeat parts of the calculations using the supplied results. Some modes share calculations to allow individual analyses to be run separately. The programs write new predictions and numerical diagnostics outside this package. See COMPUTATION.txt for the folds, randomization and model settings.

Computational scope

The covariance comparison covers 1,200 combinations of target, fold and allocation arm across the paired designs. It requires 189,000 scalar Gaussian process fits. The separate turbine analysis uses 7,200 initial fits and 14,400 fits from alternative starting values. A full run can take several hours. The 2,040 training sets in sensitivity require 128,520 channel fits, including 37,800 for the original condition partitions. A short serial comparison checks the fitted scores. Parallel Computing Toolbox is optional. With that toolbox the independent GP fits can use up to six local workers. The serial route uses the same model and partitions.

The entry point runs four groups of allocation tasks in sequence. The environmental baselines and reference allocations use the MATLAB default number of computational threads. The spectrum regressions, covariance comparisons and scalar spatial models use two threads. The external fits use one.

To resume a calculation, call the corresponding module with its original output path. The spectrum, allocation, spatial and external routines check the saved inputs, folds, model configuration, code and outputs. If these no longer match, start a fresh run. The top-level function always uses a new output directory.

Modules

Code/Spectrum/run_spectrum.m fits the polynomial models. PROTOCOL.json specifies the basis, regularization grid and condition partitions. The full mode fits 6,300 polynomial specifications. The supplement mode fits 5,040 linear reference specifications. Both select their penalties on the training folds. The two collections share the L1 and L2 models.

Code/Mechanical/run_mechanical.m fits R0, RD, R3 and R35. analyze_mechanical.py independently refits them and calculates prediction errors and paired bootstrap intervals.

Code/Allocation/prepare_allocation.m sets up the paired training sets and sufficient statistics. run_allocation(worker, packageRoot, outputRoot) executes the tasks for worker 1, 2, 3 or 4. reconstruct_predictions.py reconstructs predictions and errors. summarize_predictions.py combines the results.

Code/AllocationReference implements both sampling comparisons and evaluates the sampling variance of a subset mean. Its summarize_design.py module computes the errors for each allocation from predictions at individual channels.

Code/SpectrumDetails computes partial associations, contributions of large cycles, fitted slopes on log range and analytical examples.

Code/Shape/run_shape.m fits a scalar model for mean log damage and estimates spatial profiles from the training set. check_shape.py reconstructs the scalar predictions and error components. assessment_tables.py summarizes the design contrasts, rankings and contributions to the squared log error.

Code/Benchmarks/run_baselines.m fits interpolation, boosted trees, a shared Gaussian process with a rank selected by cross-validation, independent Gaussian processes, a rank-one model and tuned interpolation.

Code/External/prepare_external.py reconstructs the public data arrays and allocation schedules. The other modules in Code/External fit the covariance models, compare the two designs and check sensitivity to the initial parameters.

Code/Rainflow contains the cycle counter, rainflow matrices and fatigue functions. The functions take the matrix boundaries, fatigue parameters and nominal stress coefficients as inputs.

Code/Validation includes the worked spectrum example, regressions on individual and joint moment rates, fixed and fitted rankings, the four components of prediction error, training support and group validation. Its independent GPs use the model functions in Code/Allocation/dependencies. Read Results/Validation/block_results.csv with scope All47 for Table 6 and Table S39. Negative differences favor coverage. The production and fault terms in Table S40 are in regime_contributions.csv. The group plans and performance contrasts are described in COMPUTATION.txt and DATA_GUIDE.txt. The regressions in moment_rates.py supply predictions to family_contrasts.py for the reference models and channel weights. The script leading_channels.py reads the held-out shared GP predictions, computes the geometric means of the calculated damage and separates the common shift from the profile error at the leading channel.

Files

Raw contains the original tower moment histories and public load files.
Derived contains the damage workbook, response-channel identifiers, source records, workbook cell addresses, cycle counts and ranges, spectrum descriptors, sample assignments and reference predictions.
Results contains fitted parameters, predictions, error summaries and paired comparisons. Compare numerical fields by model, fold and allocation. Machine timings belong to each local run.
Code contains the MATLAB and Python modules. Commercial software and Python packages are installed separately.
The Figures directory next to Data and Code contains the quantitative plotting programs and tables for individual diagrams. FIGURE_GUIDE.txt gives the plotting instructions. The complete set of editable diagrams and vector files accompanies the manuscript.

Supplementary analyses S18 to S21

The MATLAB entry points above cover the underlying archive and the analyses
through S17. Run the following commands from Data and Code to reproduce the
additional tables. Use new output folders or supply other paths. The scripts
use the same archived inputs, with no network access.

    python -B Diagnostics/knee.py ../local_knee
    python -B Diagnostics/diagnostics.py ../local_diagnostics
    python -B Additional/grouped_means.py --out ../local_interpolation

Tables S45 and S46 use knee_summary.csv and mean_example.csv. The file
knee_history.csv records every prescribed ratio and counted spectrum. These
calculations use a prescribed peak-to-knee ratio for each spectrum.
The diagnostic script checks 21,168 workbook cells, all eight torsional
source-group fits and Table 6. Table S47 uses torsion_metrics.csv. See
model_frontier.csv, inner_choices.csv and fixed_prediction_intervals.csv for
the weight path and training-only model choices. Table S48 uses
gain_scale_sensitivity.csv. The spatial and overlap results are in
spatial_summary.csv, leader_diagnostic.csv and suffix_overlap.csv.
The reference CSV files are in Diagnostics/Results. Pass an output path to each script
to keep these reference files intact.
Table S49 uses Additional/grouped_means.csv. Its companion README gives
the allocation algorithm and all column definitions. The redrawn schedules
reuse the original test folds. The 800 paired designs share the archived responses.

Inputs for damage analysis

Derived/Damage_Labels.xlsx gives calculated damage by load component and
simulation window. Channels identify member families by elevation and, for
bending, load direction. Use these workbook values as the response data.
The cycle binary contains counts and ranges for computing load descriptors.
A separate calculation of member damage requires signed cycle means, a
transfer coefficient for each member and material parameters. The worked
stress paths use the values specified in each example.

Torsional model choice and source-group sensitivity

Diagnostics/diagnostics.py writes torsion_weight_contrast.csv and group_deletion.csv.
The first gives R35 minus R3 for pooled and equal-family WAPE, followed by the
equal-family contrast minus the pooled contrast. Percentile intervals use
100,000 draws of 17 whole groups at fixed predictions (seed 429736).
The nested comparisons in fixed_prediction_intervals.csv use 50,000 draws
(seed 20261219). The loss-scale comparison in gain_scale_sensitivity.csv
resamples conditions within load cases (10,000 draws, seed 20261220).

For group_deletion.csv remove one source group, hold out each retained group
in turn and fit all eight models on the other 15 groups. Each group of rows
reports the successive winners on the path from damage weights (xi = 0)
to equal family weights (xi = 1). The interval begins at xi_start and ends
at the next breakpoint for that deletion or at 1. Brace weights decrease
along this path. The first row per group also supplies the three optimal
models and paired error differences for the retained records. See
Results/SourceGroups/SourceGroups.csv for group membership and wind speeds.
The full refit differs from removing one group only when scoring fixed
predictions in Table S37.

Cycle selection, member responses and repeated designs (S22 to S25)

Run these analyses separately from run_study. Starting in Data and Code, use

    python Additional/Retention/retention.py
    python Additional/Mechanics/paired_torsion.py
    python Additional/Mechanics/weight_comparisons.py
    python Additional/GP/score_gp.py --out Additional/GP/Output
    python Additional/GP/joint.py
    python Additional/Decisions/decisions.py

These commands replace the derived tables. They use the supplied spectrum, channel and prediction files. To regenerate all 160 pairs of designs and refit the Gaussian processes in MATLAB, follow Additional/GP/README.txt.

Additional/Decisions/README.txt describes the operating regimes, the reference damage for each error measure and the paired comparisons. The last command computes Tables S54 and S55, the intermediate weighting of member families and the correlations between paired member responses. Use the supplied predictions or regenerate them before running the command.

Station requirements and stress paths (S26 and S27)

    python -B Additional/Extensions/mechanics.py --out ../spectrum_results

The script counts cycles from the original moment histories, keeps signed cycle
means, and calculates station maxima, the two-cycle example and controlled
changes in mean stress. See Additional/Extensions/README.txt for parameter
definitions, optional spectrum-level tables and the paired allocation analysis.

Paired predictors and training responses (Table 7 and S28)

    python -B Additional/Extensions/paired_allocation.py --out ../paired_results
    python -B Additional/MeanGP/score_meangp.py --out Additional/MeanGP/Output

The first command rebuilds the interpolators and scores the supplied channel
predictions. The second replaces five score tables using both sets of GP
predictions. To regenerate the 16,800 torsion fits for the logarithm of the
arithmetic mean, follow Additional/MeanGP/README.txt. Use the same folds and
selected runs in Additional/GP/Output for both fits.
