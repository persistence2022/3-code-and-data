CYCLE RETENTION AND PREDICTION UNDER MATCHED SIMULATION BUDGETS

Reproduction

In Data and Code/Additional/Extensions, use Python 3.12 with NumPy 2.3.5
and pandas 3.0.1. The following commands write the tables to a separate
directory. Omitting --out replaces the CSV files beside each script.

    python mechanics.py --out results
    python paired_allocation.py --out results

Both scripts accept --data followed by the path to Data and Code. The
default input is two directory levels above the script. Add --details to
mechanics.py to write baseline_spectra.csv, fixed_peak_spectra.csv,
frozen_f3_spectra.csv and scale_path.csv for individual spectra.

Cycle retention

mechanics.py reads the three DLC files in Raw using their MATLAB v5 table
layout. Derived/HistoryIndex.csv maps them to runs. For station j from 1
to 7, columns 6j+3 and 6j+4 (one-based) give My and Mz. The three-point
rainflow count retains the signed cycle mean M, full range R and count
weight (1 or 0.5). The script also reads the count and range pairs and
their index in Derived/Spectra and the 95% rows of
Additional/Retention/retention_by_spectrum.csv.

Each spectrum has r = R/max(R) and u = M/max(abs(M)). The effective
stress range divided by the knee range is x. Unit damage is proportional
to min(x^3,x^5). Sort by decreasing range, preserving the order of ties,
and split the last count weight to reach 95% of the sum. The retained
count divided by the total count is f3 for cubic weights and fD2 for
damage weights at x = 2r. All threshold comparisons for retained damage
use a tolerance of 1e-10. My denotes bending and Mz torsion.

retention.csv gives marginal values for 2,352 spectra per component.
Passes5 and Passes10 count successes at 5% and 10% count allowances.
All7 requires success at all seven stations in a run. All14 requires
both components at every station, so the joint values repeat for each
component. largest_fraction_by_run.csv gives these maxima for 336 runs.
Each spectrum has its own ordering and its own retained cycles.

fixed_peak_summary.csv compares cycle sets at max(x) = 2. For prescribed_b,
set e = r/(1 - max(0,b*u)) and x = 2e/max(e). For coupled_rho, set
q = max(0,rho*M/max(R)), a = c/max(r+c*q) and x = a*r/(1-a*q), with
c = 2. The signs of b and rho specify the transfer direction. These are
controlled dimensionless settings. Each row aggregates one component
under a specified choice of parameter and selection method.

H_frozen scores the original fD2 selection. H_roundup retains the entire
boundary record. H_tiemin and H_tiemax give the extreme shares attainable
within ties at the boundary. H_reorder_same_count sorts by corrected
range at the original count. H_new also recalculates the count needed
to reach the target. The two thresholds for below95 and below94 are
0.95 and 0.94. For the frozen selection the table also reports counts
of boundary ties, cases in which tie resolution changes the share and
cases in which it changes attainment of 95%. The median change in fD2
uses within-spectrum differences.

frozen_f3_summary.csv uses the original cubic selection and x = a*e,
where a is the peak ratio before mean correction. The suffix 3 identifies
this selection. scale_path_summary.csv instead selects by corrected range
at upper c = 2 or 4 using coupled_rho, then replaces a by 0.75a in both
numerator and denominator. It scores the frozen selection at the reduced
load. more_cycles counts spectra requiring a larger fraction after
reselection. bmax is the largest upper tensile ratio a*q in the group.

two_cycle.csv uses turning points (0.75, -0.195, 0.195, -0.25, 0.75) with
rho = 0.05 and upper a = 80/21. The two outer half cycles have range 1
and mean 0.25. The inner cycle has range 0.39 and zero mean. At 75% load,
fixed_effective_shape multiplies both corrected ranges by 0.75.
nominal_and_mean scales both nominal ranges and means before correction.
The table gives the damage share of the two outer half cycles together
and the minimum count fraction for 95% damage.

Matched allocation

paired_allocation.py uses Derived/HistoryIndex.csv and
Derived/Spectra/AnalysisRows.csv. The schedules, folds, Gaussian process
(GP) predictions and gp_pairs.csv come from Additional/GP/Output.
G, M and A use exactly the same selected training runs as GP. Within each
DLC, normalize wind speed and inflow angle by their spans across eligible
training conditions in the fold, using 1 for a zero span. Use the first
three neighbor positions or all available positions if fewer. Boundary
ties split the remaining positions equally. Divide the resulting weights
by squared distance and normalize to unit sum.

G interpolates mean log10 damage. M interpolates the logarithm of the
arithmetic mean. Exponentiate both estimates with base 10. A interpolates
the arithmetic mean directly. DLC 6.4 counts toward the training budget
and has zero weight for local predictions in the other DLCs.

paired_draws.csv pools five folds to score 47 conditions in 14 source
groups for each pair. C denotes 36 conditions under coverage and R denotes
18 under replication. Delta is C minus R. paired_summary.csv aggregates
four draws in each of 20 partitions for each model, component and budget.
Each partition reuses the same test conditions.

MeanWAPE divides the sum of absolute errors against six-run arithmetic
means by the sum of these means over conditions and channels. RunWAPE
compares predictions with each run and divides by total run damage.
ImprovedPairs counts lower MeanWAPE under C. The leading channel has the
highest reference mean within a condition and component. SevereN counts
predictions below half that leading mean. SeverePct expresses their
frequency as a percentage. LeaderShortfall sums positive deficits at
leading channels and divides by the sum of their reference means.
SevereMass is the fraction of that sum in severely underpredicted
conditions. LowerMeanNoRiseOthers counts pairs with lower MeanWAPE and
no increase in SevereN or LeaderShortfall. AllThreeLower requires strict
decreases in all three. All WAPE values are ratios.

condition_contributions.csv separates the 47 conditions using the full
denominator of each score. ReferenceShare is the condition's fraction of
the MeanWAPE denominator. RunWAPE contributions with absolute differences
of 1e-14 or less are treated as ties. Fault20 identifies the four 20 m/s
DLC 2.4 conditions. Their combined change in RunWAPE contribution is
Fault20_Delta. gp_group_influence.csv omits one source group at a time
from scoring, recomputes the denominators and holds predictions fixed.
OmittedGroup 1 removes the three production conditions at 4 m/s.

Family weighting

family_wape.csv uses the torsion predictions in
Results/Validation/moment_predictions_Source17.csv. Predictions are
transformed from log10 damage to damage before scoring the runs.
Pooled uses all torsional observations together. Equal is the arithmetic
mean of the three family WAPEs. Tower identifies the column family.
