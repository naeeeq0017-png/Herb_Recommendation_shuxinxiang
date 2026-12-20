"""Reproduce the V17 tables and paired confidence intervals from disjoint fold rankings."""
import argparse
import json
from dataset import ROOT, Data, np, f1
from main import ROLLING, block, fit_exchange, recommend
from duel import old
from check import digest, valid


def interval(group, difference):
    _, inverse, counts = np.unique(group, return_inverse=True, return_counts=True)
    totals = np.bincount(inverse, weights=difference)
    rng = np.random.default_rng(1701)
    values = []
    for _ in range(50):
        draw = rng.integers(len(counts), size=(100, len(counts)))
        values.extend(totals[draw].sum(1) / counts[draw].sum(1))
    return [float(difference.mean()), *np.quantile(values, [.025, .975]).tolist()]


def summary(d, rows):
    v = rows[:, 0].astype(int)
    assert len(v) == len(np.unique(v))
    delta = rows[:, 7] - rows[:, 6]
    return dict(n=len(v), clusters=len(np.unique(d.case[v])), changed=int(rows[:, 1].sum()),
                wins=int((delta > 0).sum()), losses=int((delta < 0).sum()),
                v11=rows[:, 4].mean(), v13=rows[:, 5].mean(), hybrid=rows[:, 6].mean(),
                duel=rows[:, 7].mean(), difference=interval(d.case[v], delta))


def run(refit):
    d = Data()
    model, threshold = fit_exchange(d, refit)
    results = {}
    rolling = []
    for tag in ROLLING + ['long']:
        a = block(d, tag, refit)
        v = a['v']
        assert a['fit'].max() < v.min() and v.min() >= d.n * 7 // 10
        seen = np.isin(d.case[v], d.case[a['fit']])
        multi = d.x[v].sum(1) > 1
        pred, changed = recommend(d, a, model, threshold)
        predictions = (a['p11'], a['p13'], old(d, a), pred)
        rows = np.column_stack((v, changed, ~seen, multi, *[f1(d.y[v], p) for p in predictions]))
        if tag == 'long':
            long = rows
        else:
            results[tag] = summary(d, rows)
            rolling.append(rows)
    rolling = np.vstack(rolling)
    np.testing.assert_array_equal(rolling[:, 0], long[:, 0])
    for name, rows in [('rolling', rolling), ('long', long)]:
        results[name] = summary(d, rows)
        print(name, results[name])
        for key, mask in [('single', rows[:, 3] == 0),
                          ('unseen_multi', (rows[:, 3] * rows[:, 2]) > 0),
                          ('seen_multi', (rows[:, 3] > 0) & (rows[:, 2] == 0))]:
            results[name + '_' + key] = summary(d, rows[mask])
    folder = ROOT / 'result'
    folder.mkdir(exist_ok=True)
    (folder / 'metrics.json').write_text(json.dumps(results, indent=2), encoding='utf8')
    if not refit and all((ROOT / 'archive' / (t + '.npz')).is_file() for t in ROLLING + ['long'] + [f'e{k}' for k in range(5)]):
        reference = json.loads((ROOT / 'duel.json').read_text(encoding='utf8'))
        for tag, row in results.items():
            for metric, value in row.items():
                np.testing.assert_allclose(value, reference[tag][metric], atol=1e-12, rtol=0)
        print('Reference metrics matched.')
        path = folder / 'submission.csv'
        if path.exists():
            valid(path, d)
            assert digest(path) == reference['test']['sha256'], 'Different CSV. Check environment or use archived base rankings.'
            print('CSV format and SHA-256 matched.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refit', action='store_true', help='Regenerate development and evaluation rankings.')
    run(parser.parse_args().refit)
