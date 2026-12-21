SIMULATION DESIGN AND MEMBER WEIGHTING

Reproduction

Use Python 3.12, NumPy 2.3.5 and pandas 3.0.1. From Data and Code/Additional/Decisions,
regenerate the six tables with

    python decisions.py

The default data root is Data and Code. The default destination is the directory
containing the script. To write separate results, use

    python decisions.py --data ../.. --out replay

The analysis uses the supplied predictions. To refit the Gaussian processes (GPs)
or recalculate the within-condition member contrasts, follow the instructions in
Additional/GP and Additional/Mechanics, respectively. All input paths below start
at Data and Code.

Simulation designs

Coverage samples 36 conditions. Replication samples 18. For each budget of 72
or 108 runs, we compare designs on 47 held-out conditions. My denotes bending
and Mz torsion. For every comparison below, the score difference is coverage
minus replication. Negative error differences favor coverage. WAPE is the sum
of absolute errors divided by the sum of the corresponding calculated damage
values. All scores and fractions are on the ratio scale.

For partitions G1 and G2 the inputs are group_schedule.csv and group_scores.csv
in Results/Validation. They link the jobs to absolute error sums and damage
totals. Each partition supplies 20 paired draws at 72 runs and ten at 108.
For the 20 further partitions, Additional/GP/Output contains training_cases.csv,
test_folds.csv and predictions_*.csv. Each partition supplies four paired draws
per budget. The model response is mean log10 damage. Exponentiation gives the
prediction used to score each test condition and channel. The reference values
are the six individual damages in Derived/Spectra/AnalysisRows.csv. All five
test folds are pooled within a draw.

Contributions by condition

groups.csv contains five sets of conditions per budget and load component.

    all          All 47 test conditions
    production   27 conditions in DLC 1.2
    fault        20 conditions in DLCs 2.4A, 2.4B and 2.4C
    fault20      Four of the fault conditions at 20 m/s
    fault_other  The other 16 fault conditions

For individual-run WAPE, compare the prediction separately with each of the
six damages. Divide the absolute error sum for the indicated set by the total
damage across all 47 conditions and all channels of that component. The same
ratio results if both sums are divided by six. For every draw, the production
and fault contributions add to the overall difference, and the fault20 and
fault_other contributions add to the fault difference.

G1 and G2 give mean paired differences in these contributions for the two
initial partitions. The remaining columns use the 80 draws across the 20
further partitions. Run_delta_contribution and Median_pair give the mean and
median paired differences. Positive_pairs counts positive differences among
80 pairs. Positive_parts counts positive four-draw means among 20 partitions.
Over and Under split Run_delta_contribution into changes in sums of positive
prediction errors and positive shortfalls with the same 47-condition
denominator. Weight gives the share of that denominator in the indicated set.

For WAPE against arithmetic mean damage, first average the six observed
damages within each condition and channel, then take absolute errors.
Within_group_mean_WAPE_delta and Within_group_median_delta summarize paired
differences in this score using the sum of those means within the indicated
set as denominator. Within_group_pairs_better counts negative differences.
The individual sets have different denominators for these three columns.

partition_means.csv gives the mean individual-run contribution difference
over four draws for each partition, set, budget and load component.

Leading-channel sensitivity

Within each condition and load component, identify the channel with the
largest six-run arithmetic mean damage. Each of these maxima is unique.
A hit occurs when the prediction there is strictly below Threshold times
the observed mean at that channel. The shortfall is the positive part of
the observed mean minus the prediction.

pair_scores.csv identifies each paired design by Budget, Target, Part and
Draw. Delta_run_WAPE and Delta_mean_WAPE compare all channels across the
47 conditions on the individual-run and arithmetic-mean scales. Shortfall
columns sum the leading-channel shortfall over all 47 conditions, including
those without a hit. Count columns record hits by design and threshold.
Suffixes 1of3 and 2of3 mean one third and two thirds. Other suffixes give
the threshold as a percentage.

sensitivity.csv reports each outcome by component, budget and threshold.

    count            Number of hits divided by 47
    weighted_by_dam  Share of total leading-channel mean damage in conditions
                     with a hit
    all_shortfall    Sum of all leading-channel shortfalls divided by total
                     leading-channel mean damage. Threshold is blank because
                     this measure uses every condition.

Avg_coverage, Avg_replication, Mean_diff and Median_diff use all 80 draws.
WAPE_improved counts pairs with Delta_mean_WAPE below zero. Among these
pairs, More, Equal and Fewer count increases, ties and decreases in the
outcome. More_and_larger_leader_shortfall counts pairs in this subset with
both an increase in the outcome and an increase in the summed shortfall.
Conditional_mean_diff averages the outcome difference over WAPE_improved
pairs. Each partition and draw reuses observations from the same archive.

Torsional member families

family_weights.csv uses Results/Validation/moment_predictions_Source17.csv.
R3 and R35 are scored with fixed held-out predictions on the damage scale.
The equal rule averages the WAPEs of diagonal braces, horizontal members
and columns. The half_brace rule weights those families by 0.50, 0.25 and
0.25, respectively. The pooled rule divides total absolute error by total
damage. Delta is R35 minus R3. P025 and P975 are the 2.5th and 97.5th
percentiles from 100,000 paired resamples of 17 intact source groups with
replacement. Both models use the same resampling counts from NumPy
default_rng with seed 429736.

correlations.csv gives the Pearson correlation matrix for 2,352 station and
record combinations in Additional/Mechanics/paired_torsion.csv. CB_c and
TC_c are centered log10 damages of horizontal members and columns. CB_DB_c
and TC_DB_c are their centered log10 damage ratios relative to braces.
Centering subtracts the mean over six runs at each station and condition.
