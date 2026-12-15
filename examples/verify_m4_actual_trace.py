"""Analyze the single-root fixed Rust trace from stdin; no corpus or learning.

Run the precise Rust test with --nocapture and pipe stdout to this script.
The two operators map different local channel pairs: their vector components
must not be combined into a common coordinate matrix without validated bridges.
"""
import json
import sys

import numpy as np


def main():
    marker = 'M4_EQUATION_TRACE='
    source = [sys.argv[1]] if len(sys.argv) == 2 else sys.stdin
    lines = [line for line in source if marker in line]
    if len(lines) != 1:
        raise SystemExit(f'expected one trace, got {len(lines)}')
    trace = json.loads(lines[0].split(marker, 1)[1])
    atoms = trace['atoms']
    root, via, target = (np.asarray(atoms[i]['vector']) for i in (0, 1, 3))
    m1 = np.asarray(trace['root_to_via_m1'])
    m2 = np.asarray(trace['via_to_target_m2'])
    raw = np.array([root @ m1 @ via, via @ m2 @ target])
    np.testing.assert_allclose(raw, trace['raw_bilinear'], atol=1e-10)
    for i, matrix in enumerate((m1, m2), 1):
        s = np.linalg.svd(matrix, compute_uv=False)
        rank = int(np.linalg.matrix_rank(matrix, tol=1e-10))
        print(f'local M{i} singular={s.tolist()} rank={rank} nullity={3-rank}')
    for name in ('baseline', 'flip_via', 'remove_root', 'negate_m2_block'):
        result = trace[name]
        print(f"{name}: paths={len(result['paths'])} messages={len(result['messages']['messages'])} "
              f"checks={result['checks']} answer={result['answer']}")
    print(f'raw bilinear={raw.tolist()} (not gated activation)')
    print('M3: abstain; no verified common-frame paired observations or independent holdout')
    print('M2: abstain; no extracted line constraints/independent bridge intervention')


if __name__ == '__main__':
    main()
