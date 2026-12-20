"""Build and verify the 2022–26 football dataset."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
from html import unescape
import json
from pathlib import Path
import re
import time
from urllib.request import Request, urlopen

EXPECTED = "4946dbc5bbba63a014b0235cd4ebc3aa5549613cf0c8b355f63f47c27254a73f"
CACHE = Path('.source-cache')

# Week, sample (1 ranked bowl, 2 CFP), first team, second team.
COHORT = {2022: [(20, 2, 'Georgia', 'TCU'),
        (18, 2, 'Georgia', 'Ohio State'),
        (18, 2, 'Michigan', 'TCU'),
        (16, 1, 'Alabama', 'Kansas State'),
        (16, 1, 'Notre Dame', 'South Carolina'),
        (16, 1, 'Tennessee', 'Clemson'),
        (16, 1, 'Texas', 'Washington'),
        (16, 1, 'USC', 'Tulane'),
        (16, 1, 'Utah', 'Penn State'),
        (16, 1, 'UTSA', 'Troy')],
 2023: [(20, 2, 'Michigan', 'Washington'),
        (18, 2, 'Michigan', 'Alabama'),
        (18, 2, 'Texas', 'Washington'),
        (16, 1, 'Georgia', 'Florida State'),
        (16, 1, 'Kansas State', 'NC State'),
        (16, 1, 'Notre Dame', 'Oregon State'),
        (16, 1, 'Ohio State', 'Missouri'),
        (16, 1, 'Oklahoma', 'Arizona'),
        (16, 1, 'Oregon', 'Liberty'),
        (16, 1, 'Penn State', 'Ole Miss'),
        (16, 1, 'Tennessee', 'Iowa')],
 2024: [(21, 2, 'Ohio State', 'Notre Dame'),
        (20, 2, 'Notre Dame', 'Penn State'),
        (20, 2, 'Ohio State', 'Texas'),
        (19, 2, 'Notre Dame', 'Georgia'),
        (19, 2, 'Ohio State', 'Oregon'),
        (19, 2, 'Penn State', 'Boise State'),
        (19, 1, 'South Carolina', 'Illinois'),
        (19, 2, 'Texas', 'Arizona State'),
        (18, 1, 'BYU', 'Colorado'),
        (18, 1, 'Miami', 'Iowa State'),
        (17, 2, 'Notre Dame', 'Indiana'),
        (17, 2, 'Ohio State', 'Tennessee'),
        (17, 2, 'Penn State', 'SMU'),
        (17, 2, 'Texas', 'Clemson')],
 2025: [(21, 2, 'Indiana', 'Miami'),
        (20, 2, 'Indiana', 'Oregon'),
        (20, 2, 'Miami', 'Ole Miss'),
        (19, 2, 'Georgia', 'Ole Miss'),
        (19, 2, 'Indiana', 'Alabama'),
        (19, 2, 'Ohio State', 'Miami'),
        (19, 2, 'Oregon', 'Texas Tech'),
        (19, 1, 'Texas', 'Michigan'),
        (19, 1, 'Vanderbilt', 'Iowa'),
        (18, 1, 'BYU', 'Georgia Tech'),
        (17, 2, 'Oklahoma', 'Alabama'),
        (17, 2, 'Ole Miss', 'Tulane'),
        (17, 2, 'Oregon', 'James Madison'),
        (17, 2, 'Texas A&M', 'Miami')]}
# CFBStats team ID, then player IDs by season for the selected primary passer.
SOURCES = {'Alabama': [8, {2022: 1110484, 2023: 1121377, 2025: 1173932}],
 'Arizona': [29, {2023: 1173984}],
 'Arizona State': [28, {2024: 2000773}],
 'BYU': [77, {2024: 1202444, 2025: 50311922}],
 'Boise State': [66, {2024: 1179630}],
 'Clemson': [147, {2022: 1110952, 2024: 1174174}],
 'Colorado': [157, {2024: 1121336}],
 'Florida State': [234, {2023: 1095394}],
 'Georgia': [257, {2022: 1086977, 2023: 1111386, 2024: 1111386, 2025: 1174433}],
 'Georgia Tech': [255, {2025: 1113467}],
 'Illinois': [301, {2024: 1122196}],
 'Indiana': [306, {2024: 1104925, 2025: 1179696}],
 'Iowa': [312, {2023: 1127660, 2025: 1120017}],
 'Iowa State': [311, {2024: 1174518}],
 'James Madison': [317, {2025: 1174601}],
 'Kansas State': [327, {2022: 1111601, 2023: 1111601}],
 'Liberty': [355, {2023: 1122648}],
 'Miami': [415, {2024: 1115986, 2025: 1111386}],
 'Michigan': [418, {2022: 1122137, 2023: 1122137, 2025: 50311695}],
 'Missouri': [434, {2023: 1112293}],
 'NC State': [490, {2023: 1097841}],
 'Notre Dame': [513, {2022: 1112711, 2023: 1097874, 2024: 1121704}],
 'Ohio State': [518, {2022: 1112744, 2023: 1122416, 2024: 1111601, 2025: 50310418}],
 'Oklahoma': [522, {2023: 1103027, 2025: 1180523}],
 'Ole Miss': [433, {2023: 1122575, 2025: 1136057}],
 'Oregon': [529, {2023: 1102633, 2024: 1103027, 2025: 2000295}],
 'Oregon State': [528, {2023: 1110952}],
 'Penn State': [539, {2022: 1088552, 2023: 1175160, 2024: 1175160}],
 'SMU': [663, {2024: 1180322}],
 'South Carolina': [648, {2022: 1105008, 2024: 2002443}],
 'TCU': [698, {2022: 1105831}],
 'Tennessee': [694, {2022: 1089789, 2023: 1095639, 2024: 2000033}],
 'Texas': [703, {2022: 1128924, 2023: 1128924, 2024: 1128924, 2025: 2001506}],
 'Texas A&M': [697, {2025: 2001279}],
 'Texas Tech': [700, {2025: 1122699}],
 'Troy': [716, {2022: 1097453}],
 'Tulane': [718, {2022: 1113752, 2025: 1202444}],
 'USC': [657, {2022: 1122439}],
 'UTSA': [706, {2022: 1089366}],
 'Utah': [732, {2022: 1097297}],
 'Vanderbilt': [736, {2025: 1174984}],
 'Washington': [756, {2022: 1095043, 2023: 1095043}]}


def fetch(key):
    """Read cached HTML or download the source page."""
    path = CACHE / key
    if path.exists():
        return path.read_text(encoding='utf8')
    if key.endswith(('-gp', '-wfei')):
        urls = ['https://bcftoys.com/' + key + ('/' if key.endswith('-gp') else '')]
    else:
        urls = ['https://' + host + '/' + key.replace('_', '/')
                for host in ('cfbstats.com', 'www.cfbstats.com')]
    for attempt in range(3):
        url = urls[attempt % len(urls)]
        try:
            req = Request(url, headers={'User-Agent': 'PeachBowl-Reproduction/1.0'})
            with urlopen(req, timeout=35) as response:
                page = response.read().decode('utf8', errors='replace')
            if '<tr' not in page.lower():
                raise ValueError('no table found')
            tmp = path.with_suffix('.tmp')
            tmp.write_text(page, encoding='utf8')
            tmp.replace(path)
            return page
        except (OSError, ValueError) as exc:
            if attempt == 2:
                raise RuntimeError(f'{url}: {exc}') from exc
            time.sleep(2**attempt)


def records(page):
    # The source tables have unclosed formatting tags and occasional nested tables.
    for row in re.findall(r'<tr\b[^>]*>(.*?)(?=</tr>|<tr\b)', page, re.I | re.S):
        cells = re.findall(r'<td\b[^>]*>(.*?)</td>', row, re.I | re.S)
        if cells:
            yield [' '.join(unescape(re.sub('<[^>]*>', '', c)).split()) for c in cells]


def number(x):
    v = float(x)
    return int(v) if v.is_integer() else v


def ratings(year):
    teams = {}
    parts = re.split(fr'<h3>(.*?) {year} Weekly Ratings</h3>', fetch(f'{year}-wfei'))
    for title, body in zip(parts[1::2], parts[2::2]):
        name = unescape(title.strip())
        teams[name] = {}
        for row in records(body):
            for offset in (0, 12):
                a = row[offset:offset+11]
                if len(a) == 11 and (a[0].isdigit() or a[0] == 'P') and a[3] != '-':
                    week = -1 if a[0] == 'P' else int(a[0])
                    teams[name][week] = [number(a[i]) for i in (3, 5, 7, 9)]
    return teams


def games_for(year):
    teams = ratings(year)
    selected = {(w, a, b): flag for w, flag, a, b in COHORT.get(year, [])}
    week = None
    for row in records(fetch(f'{year}-gp')):
        label = row[0]
        if 'Game Projection' in label:
            match = re.search(r'Week (\d+)', label)
            if match:
                week = int(match[1])
            elif 'Semifinal' in label:
                week = 18 if year < 2024 else 20
            elif label.startswith('Conference'):
                week = 14
            elif label.startswith('Bowl'):
                week = 16
            elif 'Championship' in label:
                week = 20 if year < 2024 else 21
            else:
                raise ValueError(label)
            continue
        if len(row) < 9 or week is None or (year == 2026 and week > 15):
            continue
        result = re.match(r'[WL] (\d+)-(\d+)', row[8])
        if not result:
            continue
        a, b = row[:2]
        # Only team names and final scores enter the game records from this table.
        prior = [teams[t][max(k for k in teams[t] if k < week)] for t in (a, b)]
        yield [year, week, a, b, *map(int, result.groups()), *prior,
               selected.pop((week, a, b), 0)]
    if selected:
        raise ValueError(f'Games missing in {year}: {selected}')


def roster_key(year, team):
    return f'{year}_team_{SOURCES[team][0]}_roster.html'


def log_key(year, team):
    school, players = SOURCES[team]
    return f'{year}_player_{school}_{players[year]}_passing_gamelog.html'


def roster(year, team):
    key = roster_key(year, team)
    # A pasted roster table can substitute for HTML if the site requires a browser.
    tsv = CACHE / (key + '.tsv')
    if tsv.exists():
        rows = (line.split('\t') for line in tsv.read_text(encoding='utf8').splitlines())
    else:
        rows = records(fetch(key))
    names = [row[1].strip() for row in rows
             if len(row) >= 4 and re.match('SO|FR|SR|JR|GR|GS', row[3].strip())]
    if len(names) < 60:
        raise ValueError(f'Incomplete roster: {key}')
    return names


def passing(year, week, team):
    # Fixed windows before the first bowl, quarterfinal, semifinal or title game.
    cutoff = 1210
    if year <= 2023 and week == 20:
        cutoff = 1305
    if year >= 2024:
        cutoff = {19: 1229, 20: 1305, 21: 1314}.get(week, 1210)
    totals = [0]*5
    for row in records(fetch(log_key(year, team))):
        if not re.fullmatch(r'\d{2}/\d{2}/\d{2}', row[0]):
            continue
        if row[4] == "Did not play":
            continue
        date = datetime.strptime(row[0], '%m/%d/%y')
        if (date.year-year)*1200 + date.month*100 + date.day >= cutoff:
            continue
        for j, col in enumerate((4, 5, 7, 9, 10)):
            totals[j] += int(row[col].replace(',', '') or 0)
    if not totals[0]:
        raise ValueError(f'Missing passing attempts: {year} {team}')
    return [team, *totals]


def build():
    games = [g for year in range(2022, 2027) for g in games_for(year)]
    boxes = [[y, w, passing(y, w, a), passing(y, w, b)]
             for y, w, a, b, *_, flag in games if flag]
    teams = dict.fromkeys((y, team[0]) for y, _, *pair in boxes for team in pair)
    teams.update({(2026, 'BYU'): None, (2026, 'Georgia'): None})
    rosters = {}
    for year, team in teams:
        current = roster(year, team)
        previous = set(roster(year-1, team))
        rosters[str(year)+team] = [sum(n in previous for n in current), len(current)]
    return [games, boxes, rosters]


def sources():
    for y in range(2022, 2027):
        yield f'{y}-gp'
        yield f'{y}-wfei'
    for team, (_, years) in SOURCES.items():
        for year in years:
            yield log_key(year, team)
        seasons = set(years)
        if team in ('BYU', 'Georgia'):
            seasons.add(2026)
        for year in sorted(seasons | {y-1 for y in seasons}):
            yield roster_key(year, team)


def download(key):
    try:
        fetch(key)
    except (RuntimeError, OSError) as error:
        return f'{key}: {error}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline', action='store_true', help='Require a populated cache')
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True)
    keys = list(sources())
    missing = [k for k in keys if not (CACHE/k).is_file()
               and not (k.endswith('roster.html') and (CACHE/(k+'.tsv')).is_file())]
    print(f'{len(keys)} source pages, {len(missing)} uncached', flush=True)
    if args.offline and missing:
        raise SystemExit('Missing cache files: ' + ', '.join(missing))
    if missing:
        with ThreadPoolExecutor(max_workers=3) as pool:
            failures = []
            for i, error in enumerate(pool.map(download, missing), 1):
                if error:
                    failures.append(error)
                if i % 10 == 0:
                    print(f'Processed {i}/{len(missing)}', flush=True)
        if failures:
            raise SystemExit('Missing pages. See README for local recovery.\n' + '\n'.join(failures))

    data = build()
    raw = json.dumps(data, separators=(',', ':')).encode()
    digest = sha256(raw).hexdigest()
    print('Rows (games, QB pairs, rosters):', *(len(a) for a in data))
    if digest != EXPECTED:
        raise SystemExit('Source data or layout changed. No verified output written.')
    path = Path('inputs.json')
    if path.exists() and path.read_bytes() != raw:
        raise SystemExit(f'{path} exists with different contents. Move it before continuing.')
    path.write_bytes(raw)
    print(f'Verified {path}')


if __name__ == '__main__':
    main()
