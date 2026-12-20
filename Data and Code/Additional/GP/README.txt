CHANNELWISE GAUSSIAN PROCESSES UNDER REPEATED GROUPED VALIDATION

Reproduction

Start in Data and Code/Additional/GP. The supplied Output directory contains
the allocation tables, held-out predictions and scores. To calculate the
scores directly from the supplied predictions, run the following command.
It replaces the marginal and joint score tables in Output.

    python score_gp.py --out Output
    python joint.py --out Output

To regenerate all files in a new directory, run these commands from the
same location. The second command uses 12 local MATLAB worker processes.
Set the last argument to 0 for serial fitting.

    python sample_gp.py --out replay
    matlab -batch "refit_gp(fileparts(fileparts(pwd)),fullfile(pwd,'replay'),12)"
    python score_gp.py --out replay
    python joint.py --out replay

The Python scripts also accept --data followed by the path to Data and Code.
The calculation uses Python 3.12, NumPy 2.3.5, pandas 3.0.1 and MATLAB R2024b
with Statistics and Machine Learning Toolbox. Parallel fitting uses Parallel
Computing Toolbox. Compare numerical results at the precision reported in
the paper. Model optimization may vary slightly across platforms.

Design

The source groups in Results/SourceGroups/SourceGroups.csv link conditions
with common source suffixes in Derived/HistoryIndex.csv. The sampling script
uses Derived/OuterAssignments.csv for the condition descriptors. Each of
20 random partitions allocates nine production source groups to five folds
in sets of 2, 2, 2, 2 and 1. A separate permutation assigns one of five fault
groups to each fold. Each partition thus tests 27 production and 20 fault
conditions once each. The nine parked or idling conditions remain available
for training. No source suffix occurs in both training and test data in a fold.

For each fold and budget, four paired draws vary the purchased conditions
and realization positions. Coverage selects 16, 4, 4, 6 and 6 conditions for
DLC 1.2, 2.4A, 2.4B, 2.4C and 6.4. Replication takes the first half of each
randomized list. Both lists for DLC 6.4 begin with the same two conditions
at 2 m/s. A single permutation of the six realization positions supplies
the first 2 or 3 per condition under coverage and the first 4 or 6 under
replication at budgets of 72 or 108 runs, respectively. The two allocations
match run counts within each DLC and total duration across DLCs (30,480 or
45,720 s). Each pair also shares a model fitting seed. NumPy default_rng
uses seed 202612212 for partitioning, allocation and generation of fit seeds.

Estimation

The MATLAB driver uses Derived/StudyData.mat and the channelwise models in
Code/Allocation/dependencies. It first compares two separate reference fits
with Results/Validation/group_scores.csv using group_folds.csv and
group_schedule.csv from that directory. The experiment comprises 1,600
training allocations, each with 42 bending (My) and 21 torsional (Mz)
channels. Each channel model fits the condition average of log10 damage
over the selected realizations. Predictions depend on wind speed, inflow
angle and DLC. PredLogDamage is the held-out prediction on the log10 scale.
The corresponding damage prediction is 10 raised to PredLogDamage.

Files and scores

test_folds.csv identifies the held-out conditions and source groups by
partition (Part) and fold. training_cases.csv lists the CaseID values in
each job. One predictions_*.csv file per partition records one prediction
per test condition, channel and job. The suffix is the first job number in
that partition. Job links the predictions to the training allocation.

gp_pairs.csv pools the five folds before scoring each allocation. A pair
is identified by Part, Budget and Draw. The reference observations come
from Derived/Spectra/AnalysisRows.csv. The reference mean for each channel
and condition is the arithmetic mean of all six calculated damages.

run_logRMSE  Root mean square log10 error against individual realizations.
run_WAPE     Sum of absolute errors against individual realizations divided
             by the sum of their calculated damages.
mean_WAPE    Sum of absolute errors against the reference means divided by
             the sum of these means across conditions and channels.
shortfall    Sum of positive reference mean minus prediction differences
             divided by the same sum of reference means.
excess       Sum of positive prediction minus reference mean differences
             divided by the same sum of reference means.
severe_fraction
             Fraction of condition and channel combinations with prediction
             strictly below half the reference mean.
leader_severe_fraction
             Fraction of the 47 test conditions meeting this criterion at
             the channel with the largest reference mean for that condition
             and component. Each of these maxima is unique.

Scores are separate for My and Mz. The two directional contributions sum
to mean_WAPE. All fractions and WAPE values are ratios. Delta is coverage
minus replication. In gp_summary.csv, Coverage, Replication and Delta are
means across 80 paired draws per budget. MedianDelta, DeltaQ025 and DeltaQ975
are the median and empirical 2.5th and 97.5th percentiles of Delta, with
linear interpolation. LowerCount and EqualCount count negative and zero
differences. LowerParts counts partitions with a negative average difference
over the four draws. The distributions describe variation in partitioning
and allocation within the same archive.
joint.py reads gp_pairs.csv and produces joint_scores.csv. Among pairs with a lower mean_WAPE under coverage, it counts increases in shortfall and increases, ties or decreases in leader_severe_fraction. It also gives the smallest paired difference in mean_WAPE and the extreme mean differences when omitting one pair or one partition at a time.
