"""Pregame BYU–Georgia model and conditional score simulation."""
import argparse
import json
from pathlib import Path
import math
from itertools import groupby

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit, ndtr, ndtri
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def team_features(games):
    """Filter team offense and defense jointly. All predictions precede weekly updates."""
    games.sort(key=lambda g: g[:2])
    # Indiana updates the latent state but has no new weekly predictor row.
    games.extend([
        [2026, 16, 'BYU', 'Indiana', 31, 21, [], [], 0],
        [2026, 17, 'Georgia', 'BYU', None, None,
         [1.77, .76, .92, .14], [.997, .50083, .44573, .05], 0],
    ])
    names = sorted({n for g in games for n in g[2:4]})
    index = {n: i for i, n in enumerate(names)}
    k = len(names)
    mean = np.zeros(2*k)
    identity = np.eye(2*k)
    cov = 64*identity
    previous = None

    def features(team, i, ratings):
        history = np.asarray(scores[team]).reshape(-1, 2)
        margins = history[:, 0] - history[:, 1]
        size = len(margins) + 2
        return np.r_[ratings, mean[i], mean[i+k], (history.sum(0)+54)/size,
                     margins.sum()/size, np.clip(margins, -28, 28).sum()/size,
                     margins[-4:].sum()/(len(margins[-4:])+2),
                     ((margins > 0).sum()+1)/size]

    for (year, week), batch in groupby(games, key=lambda g: tuple(g[:2])):
        if year != previous:
            if previous:
                mean *= .68
                cov = .68**2*cov + 33*identity
            scores = {n: [] for n in names}
            previous = year
        else:
            cov += 1.1*identity
        pending = []
        for _, _, a, b, sa, sb, ra, rb, flag in batch:
            i, j = index[a], index[b]
            # Score = 27 + offense - opposing defense + Gaussian game noise.
            H = np.zeros((2, 2*k))
            H[0, i] = H[1, j] = 1
            H[0, j+k] = H[1, i+k] = -1
            if ra:
                h = H[0]-H[1]
                z = (h@mean)/np.sqrt(h@cov@h + 2*10.6**2)
                diff = features(a, i, ra)-features(b, j, rb)
                yield (year, week, a, b, flag, int(sa is not None and sa > sb),
                       ndtr(z), np.r_[diff, z])
            if sa is not None:
                pending.append((H, sa, sb, a, b))
        for H, sa, sb, a, b in pending:
            scores[a].append([sa, sb])
            scores[b].append([sb, sa])
            cross = cov@H.T
            gain = cross @ np.linalg.inv(H@cross + 10.6**2*np.eye(2))
            mean += gain@([sa-27, sb-27]-H@mean)
            cov -= gain@cross.T


def stack_weights(probs, wins):
    """Fit nonnegative weights on earlier out-of-fold forecasts only."""
    equal = np.ones(3)/3

    def loss(w):
        p = np.clip(probs@w, 1e-8, 1-1e-8)
        return -np.where(wins, np.log(p), np.log1p(-p)).sum()+3*((w-equal)**2).sum()

    return minimize(loss, equal, bounds=[(0, 1)]*3, method='SLSQP',
                    constraints={'type': 'eq', 'fun': lambda w: w.sum()-1}).x


def forecast(rows):
    """Expand training windows, mirror team order and hold out later games."""
    time = np.array([100*r[0]+r[1] for r in rows])
    wins = np.array([r[5] for r in rows])
    X = np.stack([r[7] for r in rows])
    probs = np.full((len(rows), 3), np.nan)
    weights = np.zeros_like(probs)
    cuts = [202207, 202211, 202216, 202300, 202400, 202500, 202600, 202617, 202618]
    for start, stop in zip(cuts, cuts[1:]):
        train = time < start
        test = (time >= start) & (time < stop)
        past = train & np.isfinite(probs[:, 0])
        weights[test] = stack_weights(probs[past], wins[past])
        x = np.vstack([X[train], -X[train]])
        y = np.r_[wins[train], 1-wins[train]]
        scale = StandardScaler().fit(x)
        probs[test, 0] = [rows[i][6] for i in np.flatnonzero(test)]
        models = [
            LogisticRegression(solver='saga', C=.05, l1_ratio=.4,
                               max_iter=4000, random_state=13),
            HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=7,
                min_samples_leaf=35, l2_regularization=6, learning_rate=.05,
                early_stopping=False, random_state=13),
        ]
        for j, model in enumerate(models, 1):
            model.fit(scale.transform(x), y)
            forward = model.predict_proba(scale.transform(X[test]))[:, 1]
            reverse = model.predict_proba(scale.transform(-X[test]))[:, 1]
            probs[test, j] = (forward+1-reverse)/2
    return probs, weights


# Selected pregame absences. Zero means no adjustment for unverified reports.
QB_OUT = {'2022Tennessee', '2022Clemson', '2022Notre Dame', '2023Tennessee',
          '2023Florida State', '2023Ohio State', '2023Notre Dame',
          '2023Oregon State', '2023Kansas State', '2023Oklahoma', '2024Georgia'}
OPT_OUT = {'2022Tennessee': 2, '2022South Carolina': 1, '2022Notre Dame': 1,
           '2022Texas': 1, '2022Utah': 2, '2022Penn State': 1,
           '2023Penn State': 1, '2023Ohio State': 1, '2023Florida State': 2,
           '2023Oregon State': 1, '2024Illinois': 1, '2024South Carolina': 1,
           '2025Texas': 2, '2025Michigan': 2, '2025Vanderbilt': 1}


def personnel(year, week, qb, rosters):
    team, attempts, completions, yards, td, interceptions = qb
    key = str(year)+team
    injuries = {'2022Michigan': 1, '2023Ohio State': 1, '2024Ohio State': 2,
                '2024Arizona State': 1, '2024Notre Dame': 0 if week == 17 else (2 if week == 21 else 1),
                '2025Oregon': int(week == 20), '2025Miami': .5 if week == 21 else 0}
    rating = (8.4*yards+100*completions+330*td-200*interceptions)/attempts
    matched, total = rosters[key]
    unavailable = int(key in QB_OUT)
    efficiency = (rating-145)/20*attempts/(attempts+80)*(1-unavailable)
    return np.array([efficiency, (matched/total-.55)*10, -unavailable,
                     -injuries.get(key, 0), -OPT_OUT.get(key, 0)])


def player_update(rows, boxes, rosters, base, weights):
    """Estimate regularized log-odds offsets using strictly earlier bowl seasons."""
    boxes.append([2026, 17, ['Georgia', 294, 216, 2878, 27, 4],
                  ['BYU', 347, 221, 2800, 20, 9]])
    lookup = {r[:4]: i for i, r in enumerate(rows)}
    idx = [lookup[y, w, a[0], b[0]] for y, w, a, b in boxes]
    x = np.stack([personnel(y, w, a, rosters)-personnel(y, w, b, rosters)
                  for y, w, a, b in boxes])
    years = np.array([rows[i][0] for i in idx])
    flags = np.array([rows[i][4] for i in idx])
    wins = np.array([rows[i][5] for i in idx])
    logits = logit(base[idx])
    updated = np.empty_like(logits)
    prior = np.array([.06, .035, .38, .075, .08])
    sd = np.array([.09, .07, .20, .07, .07])
    for year in np.unique(years):
        past, test = years < year, years == year
        for j in range(3):
            def loss(b):
                z = logits[past, j]+x[past]@b
                return (np.logaddexp(0, z)-wins[past]*z).sum()+.5*(((b-prior)/sd)**2).sum()
            coef = minimize(loss, prior).x if past.any() else prior
            updated[test, j] = expit(logits[test, j]+x[test]@coef)

    print('Sample | Model | Correct | Brier')
    for label, mask in [('Ranked bowls', flags > 0), ('2023-25', (flags > 0) & (years > 2022)),
                        ('CFP', flags == 2)]:
        for name, p in [('Team ensemble', (base[idx]*weights[idx]).sum(1)),
                        ('Bayesian', updated[:, 0]), ('Elastic net', updated[:, 1]),
                        ('Boosting', updated[:, 2]), ('Player-adjusted ensemble', (updated*weights[idx]).sum(1))]:
            hits = ((p[mask] > .5) == wins[mask]).sum()
            print(f'{label} | {name} | {hits}/{mask.sum()} | {np.mean((p[mask]-wins[mask])**2):.4f}')
    neutral = updated[-1]@weights[-1]
    # Atlanta advantage N(1.5, 0.8²) on a 15-point margin scale.
    target = ndtr((15*ndtri(neutral)+1.5)/np.sqrt(225+.8**2))
    print(f'Georgia: neutral {neutral:.2%}, Atlanta {target:.2%}')
    return target


class Draws:
    """Seeded Mulberry32 draws for the possession model."""
    def __init__(self, seed):
        self.state = seed

    def uniform(self):
        self.state = x = (self.state + 0x6D2B79F5) & 0xffffffff
        x = ((x ^ (x >> 15)) * (x | 1)) & 0xffffffff
        x ^= (x + (x ^ (x >> 7)) * (x | 61)) & 0xffffffff
        return (x ^ (x >> 14)) / 2**32

    def normal(self):
        return math.sqrt(-2*math.log(1-self.uniform()))*math.cos(6.283185307*self.uniform())

    def gamma(self, shape):
        d = shape-1/3
        while True:
            z = self.normal()
            v = (1+z/math.sqrt(9*d))**3
            if v > 0 and math.log(self.uniform()) < .5*z*z+d*(1-v+math.log(v)):
                return d*v

    def beta(self, a, b):
        x = self.gamma(a)
        return x/(x+self.gamma(b))

    def shrink(self, observed, se, prior, sd):
        w = sd**2/(sd**2+se**2)
        return prior+w*(observed-prior)+se*math.sqrt(w)*self.normal()


# Georgia offense, Georgia defense, BYU offense, BYU defense.
# Opponent-adjusted rush/pass yards, rush/pass attempts, sacks, tackles for
# loss, red-zone trips, scores and touchdowns. Sacks count as NCAA rushes.
UNITS = [
    (6.00024616, 9.55633541, 483, 346, 14, 41, 68, 62, 53),
    (4.25403323, 5.65142830, 403, 389, 36, 78, 28, 23, 18),
    (5.03700879, 7.87790174, 479, 353, 14, 40, 54, 46, 38),
    (4.11196263, 5.26475058, 409, 430, 27, 71, 40, 32, 24),
]
# FBS offense + defense means for the six unit features below.
FBS = (9.79516651, 14.61272386, .12893397, .10255405, 1.20750399, .46664118)
PACE = (22, 15, 24, 15, 17, 23, 19, 16, 19, 14, 13, 21,
        18, 17, 20, 20, 20, 19, 21, 24, 18, 18, 17, 15)


def unit(rng, row):
    rush_yards, pass_yards, carries, attempts, sacks, losses, trips, scores, tds = row
    rush = carries-sacks
    dropbacks = attempts+sacks
    td = rng.gamma(tds+6)
    fg = rng.gamma(scores-tds+2)
    total = td+fg+rng.gamma(trips-scores+2)
    return (rng.shrink(rush_yards, 8/math.sqrt(rush), 4.9, 2),
            rng.shrink(pass_yards, 12/math.sqrt(attempts), 7.3, 3),
            rng.beta(sacks+2, attempts+28),
            rng.beta(losses-sacks+2, carries+attempts-losses+38),
            td/total, fg/total, rng.beta(rush+1, dropbacks+1))


def points_per_drive(offense, defense):
    rush, passing, sacks, losses, td, fg = [
        a+b-c for a, b, c in zip(offense, defense, FBS)]
    share = offense[-1]
    yards = share*rush+(1-share)*(passing-14*sacks)-5*losses
    return 2.25+.42*yards+.35*(7*td+3*fg)


def game(rng, slope, scale, precision):
    """Generate one Georgia/BYU score pair. Scoring conversions are assumptions."""
    beta, gamma, shrink = rng.beta, rng.gamma, rng.shrink
    strength = slope+rng.normal()*math.sqrt(scale/gamma(28.5)/precision)
    venue = 1.5+.8*rng.normal()
    special = shrink(.14, .06, 0, .2)-shrink(.05, .06, 0, .2)
    fei = (2.25+shrink(.76, .16, 0, 1)-shrink(.44573, .16, 0, 1),
           2.25+shrink(.50083, .16, 0, 1)-shrink(.92, .16, 0, 1))
    go, gd, bo, bd = [unit(rng, row) for row in UNITS]
    matchup = (points_per_drive(go, bd), points_per_drive(bo, gd))
    weight = beta(5, 15)
    mu = [a*weight+b*(1-weight) for a, b in zip(matchup, fei)]

    # Posterior rate contrasts: offense + opposing defense for each team.
    explosive = 60*(beta(57,812)+beta(32,847)-beta(47,827)-beta(22,810))
    third = 9*(beta(82,75)+beta(85,117)-beta(93,86)-beta(64,123))
    fourth = 1.75*(beta(13,7)+beta(19,11)-beta(18,12)-beta(19,14))
    field = .1854*shrink(5.9, 2, 0, 10)
    ranked = shrink(12.25, 10, 0, 25)
    margin = (mu[0]-mu[1]+special)*9.27+venue
    margin += beta(5, 15)*(explosive+third+fourth+field)
    margin = strength*(margin+beta(2, 18)*(ranked-margin))

    # Utah receives 25% weight in BYU's interception rate only.
    turnovers = [(gamma(13)/15+gamma(19)/15)/2,
                 (gamma(8.5)/14.25+gamma(7)/15+gamma(24)/15)/2]
    # Indexed by the team giving the ball away.
    returns = [beta(4,28), beta(3,24)]
    masses = [gamma(1) for _ in PACE]
    draw = rng.uniform()*sum(masses)
    for n, mass in zip(PACE, masses):
        draw -= mass
        if draw < 0:
            break
    fg = beta(15,85)
    first = int(n/2+rng.uniform())
    margin += (mu[0]-mu[1])*(n/2-9.27)*strength
    score = [0, 0]
    for i, drives in enumerate((first, n-first)):
        target = sum(mu)/2+(1-2*i)*margin/n
        # Remove baseline return scoring before simulating defensive TDs.
        baseline = (14/13, 19/13)[i]
        defensive = (19/13*3/22, 14/13*2/17)[i]
        points = (target-7*defensive/9.5)/(1-baseline/9.5)
        kick = min(fg, max(0, points/3))
        for _ in range(drives):
            if rng.uniform() < turnovers[i]/9.5:
                if rng.uniform() < returns[i]:
                    score[1-i] += 7
            else:
                u = rng.uniform()
                score[i] += 3 if u < kick else 7 if u < kick+(points-3*kick)/7 else 0
    if score[0] == score[1]:
        score[int(rng.uniform() < .5)] += 3
    return score


def simulate(target):
    """Tilt candidate margins to the ensemble probability, then sample with replacement."""
    rng = Draws(20261221)
    # Zero-intercept regression of actual on archived FEI projected margins.
    # Sufficient statistics over 49 games: sum(x²), sum(x*y), sum(y²).
    precision = 3600+4504.21
    slope = (3600+5659.8)/precision
    scale = 675+(3600+21310-slope*slope*precision)/2
    pool = np.array([game(rng, slope, scale, precision) for _ in range(50_000)])
    margin = pool[:, 0]-pool[:, 1]
    lo, hi = 0., .2
    for _ in range(28):
        mid = (lo+hi)/2
        w = np.exp(mid*margin)
        if w[margin > 0].sum()/w.sum() < target:
            lo = mid
        else:
            hi = mid
    cumulative = np.exp(lo*margin).cumsum()
    draws = np.array([rng.uniform() for _ in range(10_000)])*cumulative[-1]
    scores = pool[np.searchsorted(cumulative, draws, side='right')]
    d = scores[:, 0]-scores[:, 1]
    print(f'Georgia wins: {(d>0).sum()} | BYU wins: {(d<0).sum()}')
    print('Mean score (Georgia, BYU):', scores.mean(0))
    print(f'Within 8: {(abs(d)<=8).sum()} | Georgia by 14+: {(d>=14).sum()}')
    print('Margin P05, P50, P95:', np.sort(d)[[500, 5000, 9500]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=Path('inputs.json'),
                        help='Data file created by rebuild.py')
    path = parser.parse_args().inputs
    if not path.is_file():
        parser.error(f'{path} missing. Run python rebuild.py first.')
    games, boxes, rosters = json.loads(path.read_text(encoding='utf-8'))
    rows = list(team_features(games))
    with threadpool_limits(limits=1):
        target = player_update(rows, boxes, rosters, *forecast(rows))
    simulate(target)


if __name__ == '__main__':
    main()
