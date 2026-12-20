from pathlib import Path
import argparse
import pandas as pd


def coverage(package, output):
    t = pd.read_csv(package / 'Derived' / 'Spectra' / 'AnalysisRows.csv',
                    float_precision='round_trip')
    key = ['CaseID', 'Target', 'StationIndex']
    observations = ['PeakToPeak', 'CycleRate', 'P3']
    assert (t.groupby(key)[observations].nunique() == 1).all().all()
    t = t.drop_duplicates(key)
    assert len(t) == 4704
    records = []
    for (component, station), x in t.groupby(['Target', 'StationIndex']):
        for speed, test in x.groupby('WindSpeed'):
            train = x.loc[x.WindSpeed != speed]
            assert set(train.ConditionID).isdisjoint(test.ConditionID)
            for feature in observations:
                low, high = train[feature].min(), train[feature].max()
                records.append([component, station, speed, feature, len(train), len(test),
                                low, high, test[feature].min(), test[feature].max(),
                                int((test[feature] < low).sum()), int((test[feature] > high).sum())])
    cols = ['Target', 'StationIndex', 'WindSpeed', 'Feature', 'Training', 'Test', 'TrainingMin',
            'TrainingMax', 'TestMin', 'TestMax', 'Below', 'Above']
    result = pd.DataFrame(records, columns=cols)
    assert result.Test.sum() == 4704 * len(observations)
    output.mkdir(exist_ok=True, parents=True)
    result.to_csv(output / 'SpeedSupport.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    coverage(Path(__file__).resolve().parents[2], args.output)
