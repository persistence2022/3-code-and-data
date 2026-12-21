TRAINING RESPONSE AND TORSIONAL DAMAGE AT A BUDGET OF 108 RUNS

Design and estimands

Two channelwise Gaussian process (GP) fits differ in how they aggregate the
selected training damages D_i at each condition and location. For n selected
runs, the response labels in the score tables denote the following quantities.

    meanLog   sum_i log10(D_i) / n
    logMean   log10(sum_i D_i / n)

The second response exceeds the first by the log10 ratio of the arithmetic
to the geometric mean, with equality for identical damages. Both fits predict
a value z on the log10 scale and use 10^z as the point prediction of damage.
The change concerns the training response. All scores use the same held-out
values and the same back-transformation.

Additional/GP/Output contains the original meanLog predictions and the shared
training_cases.csv and test_folds.csv. Job identifies one training allocation
in a particular partition (Part), fold, budget, paired draw (Draw) and arm.
Coverage uses 36 conditions with three runs each. Replication uses 18 of those
conditions with six runs each. The two arms share FitSeed within a pair and
fold. The 108-run subset comprises 20 partitions, five folds per partition,
four draws and two arms, or 800 allocations with 21 torsion channels each.
The assignments and source groups are documented in Additional/GP.

refit_meangp.m reads Derived/StudyData.mat and the two allocation tables.
For logMean, dt_state_matrix computes S.D from the selected training rows.
The local fit_training_means function uses log10(S.D) as the response with
the predictor encoding, training-only scaling, kernel, initial noise rule and
optimizer settings of Code/Allocation/dependencies/fit_independent.m. Each
channel is fitted anew. Fitted hyperparameters may differ between responses.
predict_independent.m supplies held-out predictions. The six runs of a test
condition share the same predictors. Output/predictions_01.csv through
predictions_20.csv each contain 7,896 predictions, one per Job, ConditionID
and LocationID in the corresponding partition. Target is Mz. PredLogDamage
is the predicted log10 value z for the logMean model.

Reproduction

Run the following commands from Data and Code/Additional/MeanGP. To score the
supplied predictions and replace only the five score tables, run

    python score_meangp.py --out Output

To refit logMean and score the new predictions in a fresh directory, run

    matlab -batch "refit_meangp(fileparts(fileparts(pwd)),fullfile(pwd,'replay'),12)"
    python score_meangp.py --out replay

The Python command accepts --data followed by the path to Data and Code.
For serial fitting, replace 12 with 0. The calculation used MATLAB R2024b,
Statistics and Machine Learning Toolbox, Parallel Computing Toolbox for the
12-worker pool, Python 3.12, NumPy 2.3.5 and pandas 3.0.1. Numerical
optimization can vary across platforms. To regenerate meanLog, follow
Additional/GP/README.txt and use its resulting predictions and assignments
in Additional/GP/Output for both commands.

Scoring

The script matches both sets of predictions by Job, ConditionID, Target and
LocationID. Each arm pools the five folds within a Part and Draw. This gives
47 held-out conditions, 21 torsion channels per condition and six calculated
damages per condition and channel from Derived/Spectra/AnalysisRows.csv.
A cell is a condition and channel combination. The reference for each cell
is its six-run arithmetic mean. The leading channel has the largest reference
in its condition. Each of the 47 maxima is unique.

    run_logRMSE
        Root mean square error of z against log10 damage for all 5,922
        individual values.
    run_WAPE
        Sum of absolute errors of 10^z against those values divided by
        their sum.
    mean_WAPE
        Sum of absolute errors against the 987 cell references divided by
        their sum.
    shortfall, excess
        Sums of positive reference minus prediction and positive prediction
        minus reference, respectively, divided by the sum of all references.
        The two terms sum to mean_WAPE.
    severe_fraction, leader_severe_fraction
        Fractions of all cells or of the 47 leading channels, respectively,
        with prediction strictly below half the reference.
    leader_shortfall
        Sum of positive reference minus prediction differences at the 47
        leading channels divided by the sum of their references.
    fault20_contribution, fault20_under, fault20_over
        Contribution of the four fault conditions at 20 m/s (DLC 2.4A,
        2.4B and 2.4C) to run_WAPE and its two directional components.
        All three use the total damage over all 5,922 values as denominator.
        The numerators sum absolute errors, positive underpredictions and
        positive overpredictions, respectively, over 504 values.

Tables in Output

pairs.csv contains each arm's score and Delta (Coverage minus Replication)
for each response, metric and pair. Fractional scores are ratios. A negative
Delta means a lower value under coverage.

summary.csv reports means across 80 pairs and the median Delta. LowerCount,
EqualCount and HigherCount count negative, zero and positive differences.
LowerParts and HigherParts count partitions whose four draws have a negative
or positive mean difference, respectively.

joint.csv restricts each response to pairs with lower mean_WAPE under
coverage. MoreSevere, SameSevere and FewerSevere compare leading-channel
severe counts in these pairs. LargerLeaderShortfall counts pairs with higher
leader_shortfall under coverage. MoreSevereAndLarger requires both a higher
count and a higher leader_shortfall.

directions.csv cross-tabulates the signs of paired differences under the
two responses. Values of -1, 0 and 1 denote negative, zero and positive
differences, respectively. Count gives the number of pairs in each observed
combination.

sensitivity.csv gives the minimum and maximum mean Delta after omitting
one of the 80 pairs or one of the 20 partitions at a time. The comparisons
describe repeated allocations within one archive.
