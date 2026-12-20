"""Generate V17 recommendations from base rankings or by training the two rankers."""
import argparse
import csv
import json
from pathlib import Path
from dataset import Data, ROOT, np, top
from duel import design, train, calibrate, old, choose
from check import digest, valid
from hybrid import case_index

EARLY = [f'e{i}' for i in range(5)]
ROLLING = [f'r{i}' for i in range(6)]


def split(d, tag):
    ids = np.arange(d.n)
    cut = d.n * 70 // 100
    if tag == 'test':
        return ids, d.test
    if tag == 'long':
        return ids[:cut], ids[cut:]
    if tag in EARLY:
        val = np.array_split(ids[:cut], 5)[int(tag[1])]
        fit = np.setdiff1d(ids[:cut], val)
        _, cases = case_index(d)
        return fit, val[cases[val] >= 0]
    if tag in ROLLING:
        pc = 70 + 5 * int(tag[1])
        start = d.n * pc // 100
        return ids[:start], ids[start:d.n * (pc + 5) // 100]
    raise ValueError(tag)


def block(d, tag, refit=False):
    fit, v = split(d, tag)
    source = ROOT / 'archive' / (tag + '.npz')
    if refit or not source.is_file():
        from network import fit_predict
        from hybrid import train_specialist
        print('Training', tag, len(fit), len(v), flush=True)
        a, b = fit_predict(d, fit, v)
        p13 = top(a + b)
        p11 = train_specialist(d, fit, v)
    else:
        with np.load(source, allow_pickle=False) as data:
            np.testing.assert_array_equal(data['fit'], fit)
            np.testing.assert_array_equal(data['v'], v)
            p13, p11 = data['p13'], data['p11']
    for p in (p13, p11):
        assert p.shape == (len(v), 5) and p.min() >= 0 and p.max() < 805
        assert (np.diff(np.sort(p), axis=1) > 0).all()
    return design(d, fit, v, p13, p11)


def fit_exchange(d, refit=False):
    folds = [block(d, tag, refit) for tag in EARLY]
    threshold = calibrate(d, folds)
    print('Threshold', threshold)
    return train(d, folds), threshold


def recommend(d, a, model, threshold):
    pred = choose(a, model(a), threshold)
    default = old(d, a)
    changed = (np.sort(pred) != np.sort(default)).any(1)
    pred[~changed] = default[~changed]
    return pred, changed


def generate(d, refit=False, rebuild=False):
    model, threshold = fit_exchange(d, rebuild)
    a = block(d, 'test', refit or rebuild)
    result, changed = recommend(d, a, model, threshold)
    print('Changed sets:', int(changed.sum()), 'of', len(d.test))
    return result


def save(d, pred, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['user_id', 'item_ids'])
        for uid, row in zip(d.test, pred, strict=True):
            writer.writerow([int(uid), json.dumps(row.tolist(), separators=(',', ':'))])
    np.testing.assert_array_equal(pred, valid(path, d))
    print(path.name, digest(path), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--retrain', action='store_true', help='Retrain V11 and V13 for all test users.')
    parser.add_argument('--rebuild', action='store_true', help='Also retrain both rankers on each development fold.')
    parser.add_argument('--output', type=Path, default=ROOT / 'result/submission.csv')
    args = parser.parse_args()
    data = Data()
    pred = generate(data, args.retrain, args.rebuild)
    save(data, pred, args.output)
