LOCAL INTERPOLATION UNDER GROUPED VALIDATION

Run from Data and Code/Additional with Python 3.12, NumPy 2.3.5 and pandas 3.0.1.
Choose a new output folder. The script accepts a separate --data path to Data and
Code if run from a different location.

    python grouped_means.py --out local_check

Compare local_check/grouped_means.csv with the distributed grouped_means.csv
at the reported precision. No external simulation or model files are required.
The inputs are Derived/Spectra/AnalysisRows.csv, Derived/HistoryIndex.csv,
Results/SourceGroups/SourceGroups.csv and Results/Validation/group_folds.csv
and group_schedule.csv. CaseID links each purchased realization to all 63
calculated channel responses. No spectrum descriptors enter the predictors.

Study design

Each partition holds out 47 production and fault conditions over five folds.
Training allocations include the parked or idling conditions to retain the
original budget. Since the local predictors use only the same design load
case (DLC), parked observations cannot affect the predictions at these 47
test conditions. Each allocation is checked for matching cost, DLC quotas,
matched 2 m/s conditions and disjoint training and test source groups.

Archived uses the exact paired schedules of grouped validation. Redrawn uses
200 fresh paired schedules for each partition and budget, with the same folds
and quotas. Each fold independently permutes each eligible DLC condition list
and the six realization positions. Coverage takes 16, 4, 4, 6 and 6 conditions
in DLC order 1.2, 2.4A, 2.4B, 2.4C and 6.4. Replication takes the first half in
each case. The DLC 6.4 list starts with two random 2 m/s conditions followed by
four randomly ordered higher-speed conditions. The same permutation of the
six positions supplies the first 2 or 3 positions under coverage and the first
4 or 6 under replication. Draws are independent across budgets in Redrawn.
The NumPy default_rng seed is 20261220. These draws vary the training allocation
while keeping the wind simulations and test folds fixed.

Predictors

For each test condition, select the three nearest purchased conditions of
the same DLC or all such conditions if fewer than three. Scale speed and
angle by their respective ranges in the eligible outer training pool of that
DLC, using one if a range is zero. Apply normalized inverse squared Euclidean
distance weights. A boundary tie shares the remaining places equally among
all tied neighbors before normalization. No evaluated test point coincides
with a purchased point. Distances use only environmental inputs.

G   Average log10 damage over selected realizations of each training condition,
    interpolate these averages, then exponentiate to base 10.
M   Compute log10 of the arithmetic mean damage within each selected condition,
    interpolate on that scale, then exponentiate to base 10.
A   Interpolate the arithmetic means on the original damage scale.

G, M and A use identical weights. The arithmetic-geometric mean inequality
implies G <= M <= A for every prediction. Lower shortfall can therefore be
accompanied by greater excess. The reference is the unweighted arithmetic mean
of the six simulations at each test condition.

Columns and scoring

Partition 1 and 2 correspond to G1 and G2. My and Mz mean bending and torsion.
Each draw pools the predictions over all five folds before calculating a
metric. Coverage and Replication are averages over paired draws. Delta is
coverage minus replication. LowerCount counts strictly negative differences.
DeltaQ025 and DeltaQ975 are empirical percentiles of paired differences across
allocations with linear interpolation. These percentiles describe variation
across the sampled training allocations at fixed test folds.

run_logRMSE  Root mean squared log10 error against individual test runs.
run_WAPE     Sum absolute errors against individual runs divided by the sum
             of their calculated damage.
mean_WAPE    Sum absolute errors against six-run arithmetic means divided by
             the sum of these means over test conditions and channels.
shortfall    Sum of positive parts of reference mean minus prediction divided
             by the same sum of reference means.
excess       Sum of positive parts of prediction minus reference mean divided
             by the same sum of reference means.

The last two contributions sum to mean_WAPE. All WAPE values are ratios.
