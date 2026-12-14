'''Audit pre-update observations, later support and blind submissions.'''
from collections import Counter
import json
from pathlib import Path

from direction_report import ROOT as PREVIOUS, SEEDS, actions, exact, loss

ROOT = PREVIOUS.parent / 'early_direction'
VIEWS = ('live', 'initial', 'initial_masked', 'incoming', 'auxiliary', 'ranking')
MODES = ('source', 'supported', 'verified')
MODELS = tuple(f'{v}_{k}' for v in VIEWS for k in MODES)


def audit(seed, train, view):
    log = json.loads((ROOT / f'{seed}.train.json').read_text(encoding='utf8'))
    log = log[view]
    events = log['events']
    n = len(train)
    counts = Counter()
    first, paired = {}, set()
    retained = {k: [] for k in MODES}
    for x in events:
        i, step, mask = x['index'], x['step'], x['masked']
        t, b = x['truth'], x['before']
        if view == 'live':
            assert i == (step - 1) // 2 % n and mask == (step % 2 == 1)
        elif view.startswith('initial') or view == 'ranking':
            assert step == 0 and mask == (view == 'initial_masked')
        else:
            assert step == 2*i + 1 and not mask
        assert [v > 0.5 for v in b] == x['pred'] and not exact(b, t)
        extra = any(v > 0.5 and not y for v, y in zip(b, t))
        missing = any(v <= 0.5 and y for v, y in zip(b, t))
        counts['extra_only'] += extra and not missing
        counts['missing_only'] += missing and not extra
        if any(t) and not all(t):
            weakest_true = min(v for v, y in zip(b, t) if y)
            strongest_false = max(v for v, y in zip(b, t) if not y)
            counts['ordered'] += weakest_true > strongest_false
            counts['inverted'] += weakest_true < strongest_false
            counts['tied'] += weakest_true == strongest_false
        if x['first']:
            assert (i, mask) not in first
            first[i, mask] = step
            counts['first_masked' if mask else 'first_full'] += 1
        if x['paired']:
            assert i not in paired
            paired.add(i)
            assert extra and missing
            counts['paired'] += 1
            counts['paired_masked' if mask else 'paired_full'] += 1
            counts['paired_on_first_error'] += step == min(v for (j, _), v in first.items() if i == j)
            counts['paired_in_pass1'] += step <= 2*n
        if view == 'ranking':
            if x['rank'] is None:
                assert not any(t) or all(t) or weakest_true >= strongest_false
                continue
            good, bad = x['rank']
            assert t[good] and not t[bad] and b[good] == weakest_true < strongest_false == b[bad]
        elif not x['paired']:
            continue
        if not all(x['remaining']):
            continue
        counts['both_remaining'] += 1
        if not x['rate']:
            continue
        counts['loss_down'] += 1
        a = x['after']
        assert loss(a, t) + 1e-12 < loss(b, t)
        assert all((old > 0.5) != target or (new > 0.5) == target
                   for old, new, target in zip(b, a, t))
        counts['source_exact'] += exact(a, t)
        counts['source_repair'] += any((v > 0.5) != (w > 0.5) for v, w in zip(a, b))
        if view == 'ranking':
            counts['both_sides'] += a[good] > b[good] and a[bad] < b[bad]
            counts['rank_fixed'] += a[good] > a[bad]
            counts['all_ordered'] += (min(v for v, y in zip(a, t) if y)
                                      > max(v for v, y in zip(a, t) if not y))
        else:
            counts['both_sides'] += all((w > v if y else w < v)
                                        for v, w, y in zip(b, a, t) if (v > 0.5) != y)
        start = min((step+1)//2, n) if step else i+1
        prior_titles = {row[0] for row in train[:start]}
        assert x['later'] == [j for j in range(start, n)
                              if train[j][0] not in prior_titles and train[j][1] != train[i][1]]
        counts['has_later_error'] += x['verified']['checked'] > 0
        counts['with_witness'] += bool(x['verified']['witnesses'])
        counts['with_damage'] += bool(x['verified']['damaged'])
        for k in MODES:
            m = x[k]
            assert set(m['witnesses'] + m['damaged']) <= set(x['later'])
            ok = m['train_ok'] and m['source_ok']
            if k != 'source':
                ok = ok and bool(m['witnesses'])
            if k == 'verified':
                ok = ok and not m['damaged'] and m['loss_delta'] < -1e-12
            assert m['accepted'] == ok
            if ok:
                retained[k].append(i)
                counts[k] += 1
    assert list(retained.values()) == log['retained']
    assert len(first) == log['first'] and len(paired) == log['paired']
    counts['questions_with_errors'] = len({i for i, _ in first})
    return counts


def read(seed):
    rows = [json.loads(line) for line in (ROOT / f'{seed}.jsonl').read_text(encoding='utf8').splitlines()]
    assert len(rows) == 52 and len({(x['set'], x['title'], x['q']) for x in rows}) == 52
    for row in rows:
        assert row['seed'] == seed
        assert all(len(row[k]) == len(row['truth']) for k in MODELS + ('base',))
    path = PREVIOUS / f'{seed}.jsonl'
    if path.exists():
        previous = [json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]
        assert len(previous) == len(rows)
        for a, b in zip(previous, rows):
            assert all(a[k] == b[k] for k in ('title', 'set', 'q', 'text', 'truth', 'base'))
    return rows


def main():
    train = [line.split('\t') for line in Path(__file__).with_name('train.tsv')
             .read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    total, rows = {v: Counter() for v in VIEWS}, []
    for seed in SEEDS:
        cases = read(seed)
        for v in VIEWS:
            counts = audit(seed, train, v)
            total[v].update(counts)
            print(seed, v, 'errors / paired / loss down / retained',
                  counts['questions_with_errors'], counts['paired'], counts['loss_down'],
                  [counts[k] for k in MODES])
        print(seed, 'correct', [actions(cases, k)['correct'] for k in ('base',) + MODELS])
        rows.extend(cases)
    for view, counts in total.items():
        print(view, dict(counts))
    ranking = Counter()
    for x in rows:
        b, t = x['base'], x['truth']
        if exact(b, t) or not any(t) or all(t):
            continue
        good = min(v for v, y in zip(b, t) if y)
        bad = max(v for v, y in zip(b, t) if not y)
        ranking['ordered'] += good > bad
        ranking['inverted'] += good < bad
        ranking['tied'] += good == bad
        ranking['paired'] += good <= 0.5 < bad
    print('holdout baseline errors', dict(ranking))
    for k in MODELS:
        print(k, actions(rows, k))
        if not actions(rows, k)['different']:
            continue
        for split in ('review', 'transfer', 'swap'):
            print(split, actions([x for x in rows if x['set'] == split], k))
        for x in rows:
            if exact(x['base'], x['truth']) != exact(x[k], x['truth']):
                print(x['seed'], x['q'], 'correct' if exact(x[k], x['truth']) else 'regressed')
                for s, a, b in zip(x['text'], x['base'], x[k]):
                    if (a > 0.5) != (b > 0.5):
                        print(s, round(a, 4), round(b, 4))


if __name__ == '__main__':
    main()
