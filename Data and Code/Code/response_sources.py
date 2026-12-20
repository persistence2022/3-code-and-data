from argparse import ArgumentParser
from collections import Counter
from csv import DictReader, writer
from io import StringIO
from math import isclose, isfinite, log10
from pathlib import Path
from openpyxl import load_workbook

FAMILIES = {1: ('Tower', 'TC', 'Tower column'), 2: ('Brace', 'DB', 'Diagonal brace'),
            3: ('Horizontal', 'CB', 'Horizontal member')}
SHEETS = {f'bar{i}{h}': (i, (h - 1) * 45) for i in FAMILIES for h in (1, 2)}
INPUTS = {'DLC12': 'DLC12(2).mat', 'DLC64': 'DLC64(2).mat',
          **{f'DLC24{code}': 'DLC24(2).mat' for code in 'ABC'}}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_table(path, keys):
    values = {}
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        for item in DictReader(f):
            key = tuple(item[col] for col in keys)
            require(key not in values, f'Duplicate key {key} in {path.name}')
            values[key] = item
    return values


def encode(header, rows):
    buf = StringIO(newline='')
    w = writer(buf, lineterminator='\n')
    w.writerow(header)
    w.writerows(rows)
    return buf.getvalue().encode('utf-8')


def load_cells(path, cases):
    columns = ('设计载荷工况', '入流角', '风速', '风种子', '计算高度', '疲劳损伤My', '疲劳损伤Mz')
    book = load_workbook(path, read_only=True, data_only=True)
    cells = {}
    levels = {f'{h * 117 / 10:g}m': h for h in range(1, 8)}
    try:
        require(set(book.sheetnames) == set(SHEETS), 'Unexpected response sheets')
        for sheet in SHEETS:
            rows = book[sheet].iter_rows(values_only=True)
            require(next(rows) == columns, f'Unexpected headers in {sheet}')
            for line, values in enumerate(rows, 2):
                name = ''.join(values[0:4])
                require((name,) in cases and values[4] in levels, f'Unknown record at {sheet}!A{line}')
                key = (sheet, name, levels[values[4]])
                require(key not in cells, f'Duplicate workbook key {key}')
                require(all(isfinite(d) and d > 0 for d in values[5:]), f'Invalid damage at {sheet}!F{line}:G{line}')
                cells[key] = (line, values[5], values[6])
    finally:
        book.close()
    require(len(cells) == len(cases) * 7 * 6, 'Incomplete workbook')
    for (name,) in cases:
        for station in range(1, 8):
            for family in FAMILIES:
                a = cells[f'bar{family}1', name, station][2]
                b = cells[f'bar{family}2', name, station][2]
                require(a == b, f'Torsional values differ for {name}, station {station}, family {family}')
    return cells


def assemble(root):
    folder = root / 'Derived'
    cases = read_table(folder / 'CaseIndex.csv', ['CaseName'])
    history = read_table(folder / 'HistoryIndex.csv', ['CaseName'])
    require(history.keys() == cases.keys(), 'Mismatch between load records and cases')
    for key, case in cases.items():
        raw = history[key]
        require(raw['CaseID'] == case['CaseID'] and raw['ConditionID'] == case['CaseID'].rsplit('|', 1)[0]
                and int(raw['Realization']) == int(case['Seed']) and float(raw['Duration_s']) == float(case['Duration'])
                and int(raw['NumSamples']) == int(case['NumSamples']) and raw['TimeUnit'] == 's'
                and raw['MomentUnit'] == 'N m' and raw['ForceUnit'] == 'N', f'Inconsistent history {key}')
        if raw['SourceSuffix']:
            require(raw['OriginalRecord'].endswith('_s' + raw['SourceSuffix'] + '.$101'), f'Suffix mismatch for {key}')
        else:
            require(case['DLC'] in ('DLC31', 'DLC41'), f'Missing source suffix for {key}')
    spectra = read_table(folder / 'Spectra/SpectrumDescriptors.csv', ['CaseID', 'StationIndex', 'LoadComponent'])
    offsets = read_table(folder / 'Spectra/Independent_CycleBinary_Index.csv', ['CaseID', 'StationIndex', 'LoadComponent'])
    responses = read_table(folder / 'Spectra/AnalysisRows.csv', ['CaseID', 'Target', 'LocationID'])
    require(len(cases) == len({x['CaseID'] for x in cases.values()}) == 342, 'Case index mismatch')
    require(len(spectra) == 4704 and spectra.keys() == offsets.keys(), 'Spectrum index mismatch')
    selected = [x for x in cases.values() if x['DLC'] not in ('DLC31', 'DLC41')]
    require(len(selected) == 336 and len(responses) == 21168, 'Unexpected analysis size')
    cells = load_cells(folder / 'Damage_Labels.xlsx', cases)
    channels, links, seen = {}, [], set()
    for case in sorted(selected, key=lambda x: x['CaseID']):
        name, case_id = case['CaseName'], case['CaseID']
        mat = INPUTS[case['DLC']]
        require(mat == history[name,]['SourceFile'], f'Source file mismatch for {name}')
        require((root / 'Raw' / mat).is_file(), f'Missing {mat}')
        duration = float(case['Duration'])
        require(isclose(duration, 0.05 * (int(case['NumSamples']) - 1), rel_tol=1e-12), f'Duration mismatch for {name}')
        for h in range(1, 8):
            level, station = h * 117 / 10, h * 11.5
            for component, code, col, index in [('My', 'F', 6*h + 3, 1), ('Mz', 'G', 6*h + 4, 2)]:
                spec_key = (case_id, str(h), component)
                spec, interval = spectra[spec_key], offsets[spec_key]
                require(spec['CaseName'] == name and int(spec['SourceColumn']) == col
                        and component in spec['SourceChannel'] and spec['DLC'] == case['DLC']
                        and float(spec['WorkbookHeight_m']) == level and float(spec['RawStationHeight_m']) == station
                        and int(spec['NCycleRecords']) == int(interval['NumberPairs'])
                        and int(spec['NSamples']) == int(case['NumSamples']) and float(spec['Duration_s']) == duration,
                        f'Inconsistent spectrum {spec_key}')
                for sheet, (family, azimuth) in SHEETS.items():
                    if component == 'Mz' and azimuth:
                        continue
                    member, label, family_name = FAMILIES[family]
                    loc = f'h{level:04.1f}|{member}|az{azimuth}'
                    key = (case_id, component, loc)
                    row = responses[key]
                    src = cells[sheet, name, h]
                    duplicate_sheet, duplicate_cell = '', ''
                    if component == 'Mz':
                        duplicate_sheet = f'bar{family}2'
                        duplicate_cell = 'G' + str(cells[duplicate_sheet, name, h][0])
                    d = src[index]
                    require(key not in seen and spec['ConditionID'] == row['ConditionID']
                            and int(row['StationIndex']) == h and float(row['Height']) == level
                            and row['Member'] == member and float(row['Azimuth']) == azimuth
                            and all(float(row[k]) == float(spec[k]) for k in ['Seed', 'WindSpeed', 'InflowAngle'])
                            and row['DLC'] == case['DLC'] and float(row['Duration']) == float(row['Duration_s']) == duration,
                            f'Inconsistent response key {key}')
                    require(isclose(float(row['Damage']), d, rel_tol=1e-13, abs_tol=0)
                            and abs(float(row['LogDamage']) - log10(d)) < 1e-11
                            and abs(float(row['LogRate']) - log10(d/duration)) < 1e-11, f'Damage mismatch for {key}')
                    seen.add(key)
                    ch = (component, loc)
                    descriptor = (*ch, member, label, family_name, f'{level:g}', azimuth if component == 'My' else '',
                                  h, f'{station:g}', col, sheet, code, duplicate_sheet)
                    require(channels.setdefault(ch, descriptor) == descriptor, f'Conflicting channel {ch}')
                    links.append((*key, sheet, code + str(src[0]), duplicate_sheet, duplicate_cell,
                                  mat, name, col, h, interval['OffsetPairs'], interval['NumberPairs']))
    require(Counter(k[0] for k in channels) == {'My': 42, 'Mz': 21}, 'Channel count mismatch')
    require(seen == responses.keys(), 'Some analysis rows lack a source')
    channel_fields = ['Target', 'LocationID', 'Member', 'FamilyCode', 'MemberFamily', 'Elevation_m', 'BendingDirection_deg',
                      'StationIndex', 'StationHeight_m', 'SourceColumn', 'SourceSheet', 'DamageColumn', 'PairedSheet']
    link_fields = ['CaseID', 'Target', 'LocationID', 'SourceSheet', 'SourceCell', 'PairedSheet', 'PairedCell',
                   'SourceFile', 'CaseName', 'SourceColumn', 'StationIndex', 'OffsetPairs', 'NumberPairs']
    return {'ResponseChannels.csv': encode(channel_fields, (channels[k] for k in sorted(channels))),
            'DamageCellMap.csv': encode(link_fields, links)}


def main():
    parser = ArgumentParser(description='Link whole-record fatigue damage to the workbook and each spectrum to its load history.')
    parser.add_argument('--package', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output', type=Path, help='New directory outside the package for regenerated maps')
    args = parser.parse_args()
    package = args.package.resolve()
    tables = assemble(package)
    if args.output is not None:
        destination = args.output.resolve()
        require(not destination.is_relative_to(package), 'Choose an external directory')
        destination.mkdir(parents=True, exist_ok=False)
        for file, payload in tables.items():
            (destination / file).write_bytes(payload)
    else:
        for file, payload in tables.items():
            require((package / 'Derived' / file).read_bytes() == payload, f'Mapping differs in {file}')
    print('Mapped 336 simulations, 63 response channels and 21168 workbook values to 4704 load spectra.')


if __name__ == '__main__':
    main()
