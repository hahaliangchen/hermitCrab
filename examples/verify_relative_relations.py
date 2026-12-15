"""Fixed synthetic observations: can a wrong answer preserve a useful relation?

Run: python -B examples/verify_relative_relations.py
No text/model access, gradient updates, or persistent state. Columns are 3D vectors.
Coordinate bridges are proper rotations. A *relation* may also reverse orientation.
"""
import numpy as np

from verify_room_assembly import I, bridge, rotation


TRIALS = 96
EPS = 1e-9
LIMIT = 0.05  # fixed synthetic vector-error tolerance, not a model threshold


def directions(rng, n):
    x = rng.normal(size=(3, n))
    return x / np.linalg.norm(x, axis=0)


def errors(a, b):
    return np.linalg.norm(a - b, axis=0)


def estimate(x, y):
    """Two closed-form hypotheses from paired observations, no transform labels.

    Maximize trace(T.T @ y @ x.T). For an orthogonal involution T=T.T,
    only the symmetric part contributes; its spectral sign is optimal.
    The unrestricted orthogonal alternative is the polar factor.
    """
    c = y @ x.T
    u, singular, vt = np.linalg.svd(c)
    if singular[-1] <= EPS:
        return None  # no extrapolation from an unobserved dimension
    values, axes = np.linalg.eigh((c + c.T) * 0.5)
    flip = axes[:, values < 0]
    opposite = flip @ flip.T
    return I - 2 * opposite, u @ vt, I - opposite, opposite


def observe(rng, x, y, sigma):
    # New local frames for every batch. Neither calibration anchor is a response.
    anchors = rotation(rng)[:, :2].T
    readings = []
    for world_values in (x, y):
        room = rotation(rng)
        local = room.T @ world_values
        noisy = anchors @ room + sigma * rng.normal(size=(2, 3))
        to_common = bridge(noisy, anchors)
        assert to_common is not None and np.linalg.det(to_common) > 0
        readings.append(to_common @ (local + sigma * rng.normal(size=local.shape)))
    return readings


def trial(rng, kind, sigma):
    basis = rotation(rng)
    # Fixture only. map labels, basis, and true axes do not enter estimate().
    maps = (I, np.diag([1., 1., -1.]), np.diag([1., -1., -1.]), -I,
            np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]))
    relation = basis @ maps[kind] @ basis.T if kind < len(maps) else None
    samples = []
    for count in (6, 4, 12):
        x = directions(rng, count)
        random_y = directions(rng, count)  # paired draws across conditions
        y = random_y if relation is None else relation @ x
        if count == 12:
            test_x, test_y = x, y
        samples.append(observe(rng, x, y, sigma))
    (x, y), (vx, vy), (tx, ty) = samples
    mirror, general, common, flipped = estimate(x, y)
    assert np.linalg.norm(common @ flipped) < EPS
    assert np.linalg.norm(common + flipped - I) < EPS
    assert np.linalg.norm(mirror @ mirror - I) < EPS
    # Test predictions are never used to choose the operator or its subspaces.
    candidates = (mirror, general)
    choice = next((i for i, op in enumerate(candidates)
                   if max(errors(op @ vx, vy)) <= LIMIT), 2)
    # Score only after selection. Compare two counterfactuals on the same batch:
    # remove sensor noise OR supply the true operator, never both to the solver.
    failed = clean_failed = oracle_failed = False
    if choice != 2:
        op = candidates[choice]
        failed = max(errors(op @ tx, ty)) > LIMIT
        clean_failed = max(errors(op @ test_x, test_y)) > LIMIT
        if relation is not None:
            oracle_failed = max(errors(relation @ tx, ty)) > LIMIT
    if kind < 4:
        # Independently score both invariant and sign-changing projections.
        true_flip = (I - relation) * 0.5
        subspace_error = np.linalg.norm(flipped - true_flip, ord=2)
        if sigma == 0:
            assert round(np.trace(flipped)) == kind
            assert subspace_error < EPS
            assert max(errors(common @ tx, common @ ty)) < EPS
            assert max(errors(flipped @ tx, -flipped @ ty)) < EPS
            # Use P+ and P- to reconstruct BOTH observers, not just the axis.
            assert max(errors(common @ tx - flipped @ tx, ty)) < EPS
    else:
        subspace_error = None
    return choice, failed, clean_failed, oracle_failed, subspace_error


def paired_trials():
    print('sigma case     involution other abstain noisy_fail clean_fail true_op_fail p95_projector_gap')
    kinds = ('same', 'reflect', 'halfturn', 'inverse', 'quarter', 'random')
    for sigma in (0., 0.003, 0.015):
        for kind, name in enumerate(kinds):
            rng = np.random.default_rng(31415)
            outcomes = [trial(rng, kind, sigma) for _ in range(TRIALS)]
            counts = np.bincount([row[0] for row in outcomes], minlength=3)
            failed, clean, oracle = np.sum([r[1:4] for r in outcomes], axis=0)
            if sigma == 0:
                expected = 0 if kind < 4 else (1 if kind == 4 else 2)
                assert counts[expected] == TRIALS and failed == clean == oracle == 0
            gaps = [r[4] for r in outcomes if r[4] is not None]
            p95 = f'{np.quantile(gaps, .95):.6f}' if gaps else '-'
            print(f'{sigma:.3f} {name:8s} {counts[0]:3} {counts[1]:3} {counts[2]:3} '
                  f'{failed:3} {clean:3} {oracle:3} {p95}')


def reference_switch():
    # Each new vector is queried in BOTH contexts. Only one of them needs a flip.
    rng = np.random.default_rng(729)
    basis = rotation(rng)
    n = basis[:, 2]
    t = I - 2 * np.outer(n, n)
    x = directions(rng, 6)
    _, _, keep, flip = estimate(*observe(rng, x, t @ x, 0.))
    z = directions(rng, 128)
    a, b = observe(rng, z, t @ z, 0.)
    # Context bit comes from the fixture, not inferred from text.
    targets = np.column_stack((a, b))
    original = np.tile(a, 2)
    switched = (keep - flip) @ original
    scoped = np.column_stack((a, (keep - flip) @ a))
    scores = [int(np.sum(errors(p, targets) < EPS)) for p in (original, switched, scoped)]
    assert scores == [128, 128, 256]
    assert max(errors(keep @ a, keep @ b)) < EPS
    assert max(errors(flip @ a, -flip @ b)) < EPS
    print('same input, paired contexts: unchanged / always flip / conditional:', scores, '/256')
    # Hide the context bit. A separate calibration reading, not the query answer,
    # can distinguish observers unless the reading lies on their common plane.
    hints = directions(rng, 256)
    seen = np.column_stack((hints[:, :128], t @ hints[:, 128:]))

    def decide(probe, observed):
        same = errors(probe, observed) < EPS
        other = errors((keep - flip) @ probe, observed) < EPS
        known = same ^ other
        prediction = np.where(other, switched, original)
        return known, prediction

    known, answer = decide(hints, seen)
    assert known.all() and max(errors(answer, targets)) < EPS
    common_hints = basis[:, :2] @ rng.normal(size=(2, 256))
    common_seen = np.column_stack((common_hints[:, :128], t @ common_hints[:, 128:]))
    known_on_plane, _ = decide(common_hints, common_seen)
    assert not known_on_plane.any()
    print('hidden role: separate cue resolves', known.sum(), 'of 256; in-plane cue resolves',
          known_on_plane.sum(), 'of 256')


def blind_plane():
    # Correct observations in a plane cannot distinguish identity from reflection.
    # Get both completions from the visible plane, not the hidden normal.
    rng = np.random.default_rng(392)
    detected = np.zeros(2, dtype=int)
    for _ in range(TRIALS):
        q = rotation(rng)
        z = q[:, :2] @ rng.normal(size=(2, 6))
        t = q @ np.diag([1., 1., -1.]) @ q.T
        x, y = observe(rng, z, t @ z, 0.)
        assert estimate(x, y) is None and max(errors(x, y)) < EPS
        u, _, _ = np.linalg.svd(x)
        alt = I - 2 * np.outer(u[:, -1], u[:, -1])
        options = q[:, rng.permutation(3)]
        best = np.argmax(errors(options, alt @ options))
        for arm, idx in enumerate((0, best)):
            ask = options[:, idx]
            detected[arm] += np.linalg.norm(t @ ask - ask) > LIMIT
    assert detected[1] == TRIALS
    print('plane: identity looks correct on all original pairs; one extra probe detects',
          detected.tolist(), '/', TRIALS, '(first vs max disagreement)')


def confound():
    # Two explanations for identical observations, including arbitrarily many
    # held-out examples. U is a real half-turn OR a shared faulty upstream bridge.
    rng = np.random.default_rng(3927)
    q = rotation(rng)
    u = q @ np.diag([1., -1., -1.]) @ q.T
    x = directions(rng, 18)
    witness = x[:, 6:]
    rooms = (rotation(rng), rotation(rng))
    # Each downstream route has its own coordinates but both consume the same feed.
    def routes(feed, op, observations):
        out = []
        for room in rooms:
            local = room.T @ feed @ observations
            out.append(op @ room @ local)
        return out

    genuine = routes(I, u, x)
    fault = routes(u, I, x)
    assert all(max(errors(a, b)) < EPS for a, b in zip(genuine, fault))
    operator = estimate(x[:, :6], fault[0][:, :6])[0]
    for out in genuine + fault:
        assert max(errors(operator @ x[:, 6:], out[:, 6:])) < EPS
    # Replace only the shared feed by an independent, calibrated one.
    after_real = routes(I, u, witness)
    after_fault = routes(I, I, witness)
    matched = [int(np.sum(errors(operator @ witness, pair[0]) < EPS))
               for pair in (after_real, after_fault)]
    assert matched == [12, 0]
    print('shared feed: both mechanisms pass 12/12 unseen; after bypass', matched, '/12')


if __name__ == '__main__':
    paired_trials()
    reference_switch()
    blind_plane()
    confound()
