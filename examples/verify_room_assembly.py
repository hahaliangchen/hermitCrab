"""Small, synthetic, learning-free room assembly probe. Run with Python + NumPy.

A -> B -> D and A -> C -> D. Rotations map local vectors into their parent
frame, never directly sum unrelated rooms. The simulator sees local observations;
only the fixture/scorer knows the world axes. No model, corpus or memory I/O.
"""
from dataclasses import dataclass, replace
from itertools import product

import numpy as np


I = np.eye(3)
EDGES = ((0, 1), (1, 3), (0, 2), (2, 3))
# Synthetic instrument limits, fixed before the sweep; not model thresholds.
EPS = 1e-9
TOL = 0.02


def unit(x):
    return x / np.linalg.norm(x)


def rotation(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q[:, 2] *= np.linalg.det(q)
    return q


def frame(x, y):
    # Two non-collinear anchor directions determine a right-handed frame.
    x = unit(x)
    z = np.cross(x, unit(y))
    if np.linalg.norm(z) < EPS:
        return None
    z = unit(z)
    return np.column_stack((x, np.cross(z, x), z))


def bridge(src, dst):
    a, b = frame(*src), frame(*dst)
    return None if a is None or b is None else b @ a.T


def signed_consistent(edges):
    """Same scoped port: x_j = s_ij x_i. Never equate all ports of a room."""
    graph = {}
    for a, b, sign in edges:
        graph.setdefault(a, []).append((b, sign))
        graph.setdefault(b, []).append((a, sign))
    values = {}
    for start in graph:
        if start in values:
            continue
        values[start] = 1
        todo = [start]
        while todo:
            a = todo.pop()
            for b, sign in graph[a]:
                predicted = values[a] * sign
                if b not in values:
                    values[b] = predicted
                    todo.append(b)
                elif values[b] != predicted:
                    return False
    return True


def check_cycles():
    # Independent oracle: enumerate all possible binary polarities, not paths.
    valid = caught = 0
    for signs in product((-1, 1), repeat=4):
        edges = [(i, j, s) for (i, j), s in zip(EDGES, signs)]
        feasible = any(all(p[i] == s * p[j] for i, j, s in edges)
                       for p in product((-1, 1), repeat=4))
        assert signed_consistent(edges) == feasible
        valid += int(feasible)
        caught += int(not feasible)
    # Veto applies to one fact port; the two D endpoints are no longer identical.
    scoped = [(0, 1, 1), (1, 'D:left', 1), (0, 2, 1), (2, 'D:right', -1)]
    assert signed_consistent(scoped)
    # Two sign errors can preserve a complete cycle while reversing A -> D.
    # Loop consistency cannot substitute for a separate binding witness.
    consistent = [(i, j, s) for (i, j), s in zip(EDGES, (-1, 1, -1, 1))]
    assert signed_consistent(consistent)
    assert not signed_consistent(consistent + [(0, 3, 1)])
    print('double flip: loop accepts; independent A-D binding vetoes')
    print(f'polarity: feasible={valid}, pairwise-only false joins={caught}, scoped split=ok')


@dataclass(frozen=True)
class Path:
    root: int
    source: int  # actual evidence occurrence, not a room or a node ID
    start: np.ndarray  # A -> intermediate
    end: np.ndarray    # intermediate -> D
    direction: np.ndarray  # free local direction of this line
    point: np.ndarray      # local measurement
    poles: tuple  # current A and intermediate PV observations

    def status(self):
        a, b = self.poles
        if b is None:
            return 'unknown'
        similarity = (self.start @ a) @ b
        if similarity < -1 + TOL:
            return 'conflict'
        return 'ok' if similarity > 1 - TOL else 'unknown'


def scene(rng, noise=0., angle=90.):
    rooms = [rotation(rng) for _ in range(4)]  # local -> world, fixture only
    bridges = []
    for a, b in EDGES:
        anchors = rotation(rng)[:, :2].T
        x = anchors @ rooms[a]
        y = anchors @ rooms[b] + noise * rng.normal(size=(2, 3))
        bridges.append(bridge(x, y))
    # Two independent partial sensors of a hidden 3D vector. Neither sensor
    # returns the vector itself. A third measurement is reserved for scoring.
    u, v, _ = rotation(rng).T
    theta = np.deg2rad(angle)
    dirs = (u, np.cos(theta) * u + np.sin(theta) * v)
    truth = unit(rng.normal(size=3))
    paths = []
    for i, d in enumerate(dirs):
        mid = rooms[1 + i]
        pole = unit(rng.normal(size=3))
        projected = truth - d * (d @ truth)
        local = mid.T @ projected + noise * rng.normal(size=3)
        paths.append(Path((0, 9)[i], i, *bridges[2*i:2*i+2], mid.T @ d, local,
                          (rooms[0].T @ pole, mid.T @ pole)))
    test_axis = unit(rng.normal(size=3))
    first = rooms[0].T @ test_axis
    # Simulate three available exact scalar probes at A, outside the assembly.
    # First is random, others span its orthogonal complement. Only one is read.
    second = unit(np.cross(first, I[np.argmin(abs(first))]))
    axes = (first, second, np.cross(first, second))
    checks = [(axis, (rooms[0] @ axis) @ truth) for axis in axes]
    return paths, checks, rooms[3].T @ truth


def expanded(paths):
    # Solve k - t_i d_i = p_i for both unknown depths and the common k in D.
    rows, rhs = [], []
    for i, p in enumerate(paths):
        block = np.zeros((3, 5))
        block[:, :3] = I
        block[:, 3 + i] = -p.end @ p.direction
        rows.append(block)
        rhs.append(p.end @ p.point)
    sol, _, rank, _ = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=EPS)
    return sol[:3] if rank == 5 else None


def compile_ports(paths):
    # Eliminate t_i locally. Store the operator, NOT last time's measurement.
    # Row blocks are in D's frame. Keep the port's root even if order changes.
    blocks = {p.root: p.end @ (I - np.outer(p.direction, p.direction)) for p in paths}
    h = sum(blocks[p.root] @ p.end.T for p in paths)
    if np.linalg.matrix_rank(h, tol=EPS) < 3:
        return None
    return {r: np.linalg.solve(h, block) for r, block in blocks.items()}


def replay(ports, paths):
    return sum(ports[p.root] @ p.point for p in paths)


def diagnose(paths, k, held):
    a, b = paths
    left, right = a.end @ a.start, b.end @ b.start
    loop = np.linalg.norm(left - right, ord=2)
    axis, measurement = held
    residual = abs((left @ axis) @ k - measurement)
    line = max(np.linalg.norm(np.cross(p.end @ p.direction, k - p.end @ p.point))
               for p in paths)
    return loop, line, residual


def route(paths, held, ports):
    # Fixed bridge + direction bank. A changed geometry requires recompilation.
    live = [p for p in paths if p.status() == 'ok']
    distinct = len({p.source for p in live}) == 2
    if ports is not None and distinct:
        k = replay(ports, live)
        if max(diagnose(live, k, held)) <= TOL:
            return k, {p.root: ports[p.root] @ p.point for p in live}
    # Reopen valid paths separately, retaining their original projected messages.
    return None, {p.root: p.end @ p.point for p in live}


def check_replay(rng):
    paths, checks, truth = scene(rng)
    held = checks[0]
    a, b = paths
    ports = compile_ports(paths)
    before = expanded(paths)
    k, messages = route(paths[::-1], held, ports)
    assert np.linalg.norm(k - before) < EPS and np.linalg.norm(k - truth) < EPS
    assert set(messages) == {0, 9} and np.linalg.norm(messages[9]) > EPS
    assert not np.allclose(messages[9], messages[0])
    # Compare each port with an independent solve. A measurement of zero is
    # different from a missing measurement: both lines still impose constraints.
    for p in paths:
        only = [q if q.root == p.root else replace(q, point=np.zeros(3)) for q in paths]
        assert np.linalg.norm(messages[p.root] - expanded(only)) < EPS
    changed = [replace(p, point=-p.point) for p in paths]
    new, _ = route(changed, (held[0], -held[1]), ports)
    assert np.linalg.norm(new - expanded(changed)) < EPS
    assert np.linalg.norm(new - before) > 1
    print('replay: expanded=compressed, roots=0,9; reversed order and changed input=ok')
    print(f'  dropped feedback error={np.linalg.norm(before):.4f}, '
          f'first-root-only error={np.linalg.norm(messages[0] - before):.4f}')
    # Same observations and geometry, change only the eligibility of branch A.
    for label, altered, expected in [
        ('V', replace(a, poles=(a.poles[0], -a.poles[1])), {9}),
        ('gap', replace(a, poles=(a.poles[0], None)), {9}),
        ('same occurrence', replace(a, source=b.source), {0, 9}),
    ]:
        current = [altered, b]
        blind = replay(ports, current)
        assert max(diagnose(current, blind, held)) < EPS
        rejected, survivors = route(current, held, ports)
        assert rejected is None and set(survivors) == expected
        assert np.linalg.norm(survivors[9] - b.end @ b.point) < EPS
        restored, _ = route(paths, held, ports)
        assert np.linalg.norm(restored - before) < EPS
        print(f'  {label}: geometry accepts, guarded rejects, live={sorted(survivors)}, restored=ok')
    bad = [a, replace(b, end=rotation(rng) @ b.end)]
    assert diagnose(bad, before, held)[0] > TOL
    assert route(bad, held, compile_ports(bad))[0] is None
    assert bridge((I[0], -I[0]), (I[1], -I[1])) is None
    parallel, _, _ = scene(rng, angle=0.)
    assert compile_ports(parallel) is None and expanded(parallel) is None
    print('broken loop, collinear anchors, parallel lines: no unique accepted assembly')


def choose_check(paths, axes):
    # Query one available axis most aligned with the weakest direction of H.
    # Only geometry and the probe directions are available here, not responses.
    directions = [p.end @ p.direction for p in paths]
    h = sum(I - np.outer(d, d) for d in directions)
    _, eigvecs = np.linalg.eigh(h)
    weak_in_a = paths[0].start.T @ paths[0].end.T @ eigvecs[:, 0]
    return np.argmax(np.abs(axes @ weak_in_a))


def sweep():
    print('angle noise | first:accepted/bad | weakest:accepted/bad | p95 error (all) | max replay gap')
    for angle, noise in [(90, 0), (90, .001), (10, .001), (1, .001), (90, .01)]:
        rng = np.random.default_rng(777)  # paired draws across all settings
        errors, gaps = [], []
        counts = np.zeros((2, 2), dtype=int)
        for _ in range(128):
            paths, checks, truth = scene(rng, noise, angle)
            ports = compile_ports(paths)
            full = expanded(paths)
            assert ports is not None and full is not None
            gaps.append(np.linalg.norm(full - replay(ports, paths)))
            error = np.linalg.norm(full - truth)
            errors.append(error)
            choice = choose_check(paths, np.array([axis for axis, _ in checks]))
            for arm, idx in enumerate((0, choice)):
                candidate, _ = route(paths, checks[idx], ports)
                if candidate is not None:
                    counts[arm, 0] += 1
                    counts[arm, 1] += int(error > TOL)
        assert max(gaps) < EPS
        if not noise:
            assert np.all(counts[:, 0] == 128) and max(errors) < EPS
        rates = ' | '.join(f'{passed:3}/{bad:3}' for passed, bad in counts)
        print(f'{angle:5} {noise:5.3f} | {rates} | '
              f'{np.quantile(errors, .95):.6f} | {max(gaps):.2e}')


if __name__ == '__main__':
    check_cycles()
    check_replay(np.random.default_rng(31))
    sweep()
