"""The fast grading in roi.evaluate must give the same answers as placing every candidate
in the whole sorted field, one slate at a time (the original method, kept here)."""
import numpy as np
import pandas as pd
import pytest

from ffsim.contest import Contest
from ffsim.roi import evaluate, lineup_scores


def evaluate_one_slate_at_a_time(candidates, field, scores, contest, chunk=200, keep_payouts=False):
    fields = [field] if isinstance(field, np.ndarray) else list(field)
    n_field, n_sims = len(fields[0]), scores.shape[1]
    scale = (contest.entries - 1) / (n_field + 1)
    paid = len(contest.payouts)
    n = len(candidates)
    total, total_sq, wins, top1, top01, cashes = (np.zeros(n) for _ in range(6))
    dupes = np.zeros(n)
    payouts = np.zeros((n, n_sims), dtype=np.float32) if keep_payouts else None
    chunk = min(chunk, max(1, -(-n_sims // len(fields))))
    for turn, start in enumerate(range(0, n_sims, chunk)):
        block = scores[:, start : start + chunk]
        field_scores = np.sort(lineup_scores(fields[turn % len(fields)], block), axis=0)
        cand_scores = lineup_scores(candidates, block)
        for col in range(block.shape[1]):
            left = np.searchsorted(field_scores[:, col], cand_scores[:, col], side="left")
            right = np.searchsorted(field_scores[:, col], cand_scores[:, col], side="right")
            above, tied = n_field - right, right - left
            prize = contest.expected_payout(above, tied, n_field)
            rank = (above + 0.5) * scale + 1
            total += prize
            if keep_payouts:
                payouts[:, start + col] = prize
            total_sq += prize**2
            wins += (above == 0) / np.maximum((tied + 1) * scale, 1.0)
            top1 += rank <= 0.01 * contest.entries
            top01 += rank <= 0.001 * contest.entries
            cashes += rank <= paid
            if start == 0 and col == 0:
                dupes = tied * scale
    mean = total / n_sims
    results = pd.DataFrame({
        "roi_pct": 100 * (mean / contest.entry_fee - 1),
        "roi_se_pct": 100 * np.sqrt(np.maximum(total_sq / n_sims - mean**2, 0) / n_sims) / contest.entry_fee,
        "win_pct": 100 * wins / n_sims, "top1_pct": 100 * top1 / n_sims, "top01_pct": 100 * top01 / n_sims,
        "cash_pct": 100 * cashes / n_sims, "expected_dupes": dupes,
    })
    return (results, payouts) if keep_payouts else results


def problem(seed, n_field=3000, n_players=40, n_sims=450, coarse=True):
    """A slate where ties are common: few distinct lineups (so the field is full of
    duplicates) and scores in whole points."""
    rng = np.random.default_rng(seed)
    pool = np.sort(np.array([rng.choice(n_players, 9, replace=False) for _ in range(400)]), axis=1)
    fields = [pool[rng.integers(0, len(pool), n_field)] for _ in range(3)]
    scores = rng.gamma(2.0, 5.0, size=(n_players, n_sims)).astype(np.float32)
    if coarse:
        scores = np.round(scores)
    candidates = np.vstack([pool[:60], np.sort(np.array([rng.choice(n_players, 9, replace=False) for _ in range(60)]), axis=1)])
    return candidates, fields, scores


def contest(entries, paid):
    prizes = np.sort(np.random.default_rng(0).uniform(10, 1000, paid))[::-1]
    prizes[0] = 20000.0
    return Contest("test", 20.0, entries, prizes)


@pytest.mark.parametrize("entries,paid,n_field", [
    (100_000, 20_000, 3000),      # a big contest sampled with a small field: only part of it sorted
    (3001, 700, 3000),            # field the size of the contest
    (3001, 2900, 3000),           # almost everyone paid: the whole field is sorted
    (500_000, 300, 3000),         # few paid places: the top 1% reaches further than the prizes
    (3001, 3001, 3000),           # everyone paid: lineups below the whole field still win something
])
@pytest.mark.parametrize("coarse", [True, False])
def test_same_answers_as_one_slate_at_a_time(entries, paid, n_field, coarse):
    candidates, fields, scores = problem(1, n_field=n_field, coarse=coarse)
    game = contest(entries, paid)
    want, want_pay = evaluate_one_slate_at_a_time(candidates, fields, scores, game, chunk=64, keep_payouts=True)
    got, got_pay = evaluate(candidates, fields, scores, game, chunk=64, keep_payouts=True)
    pd.testing.assert_frame_equal(got, want, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(got_pay, want_pay, rtol=1e-6, atol=1e-4)


@pytest.mark.parametrize("entries,paid", [(100_000, 20_000), (3001, 3001), (500_000, 300)])
def test_graphics_card_method_gives_the_same_answers(monkeypatch, entries, paid):
    """The one-search placement used on the graphics card, run here with NumPy."""
    import ffsim.roi as roi
    monkeypatch.setattr(roi, "_PLACE_AT_ONCE", True)
    candidates, fields, scores = problem(4)
    game = contest(entries, paid)
    want, want_pay = evaluate_one_slate_at_a_time(candidates, fields, scores, game, chunk=64, keep_payouts=True)
    got, got_pay = evaluate(candidates, fields, scores, game, chunk=64, keep_payouts=True)
    pd.testing.assert_frame_equal(got, want, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(got_pay, want_pay, rtol=1e-6, atol=1e-4)


def test_threads_do_not_change_the_answer():
    candidates, fields, scores = problem(2)
    game = contest(100_000, 20_000)
    one = evaluate(candidates, fields, scores, game, chunk=50, threads=1)
    many = evaluate(candidates, fields, scores, game, chunk=50, threads=4)
    pd.testing.assert_frame_equal(one, many, rtol=0, atol=0)


def test_single_field_and_small_candidate_groups(monkeypatch):
    candidates, fields, scores = problem(3)
    game = contest(100_000, 20_000)
    want = evaluate_one_slate_at_a_time(candidates, fields[0], scores, game)
    got = evaluate(candidates, fields[0], scores, game)
    pd.testing.assert_frame_equal(got, want, rtol=1e-9, atol=1e-9)


class _OnCard(np.lib.mixins.NDArrayOperatorsMixin):
    """A stand-in for an array on the graphics card. Like a CuPy array it will not mix
    with NumPy arrays, turn into one without .get(), or go through NumPy's own functions,
    so code that would fail on a real card fails here too."""

    def __init__(self, data):
        self._data = data

    @staticmethod
    def unwrap(value, host_ok=False):
        if isinstance(value, _OnCard):
            return value._data
        if isinstance(value, np.ndarray) and not host_ok:
            raise TypeError("a NumPy array mixed with arrays on the graphics card")
        if isinstance(value, (list, tuple)):
            return type(value)(_OnCard.unwrap(v, host_ok) for v in value)
        return value

    @staticmethod
    def wrap(value):
        if isinstance(value, (np.ndarray, np.generic)):        # CuPy gives 0-d arrays, not scalars
            return _OnCard(np.asarray(value))
        if isinstance(value, tuple):
            return tuple(_OnCard.wrap(v) for v in value)
        return value

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        out = kwargs.pop("out", None)
        if out is not None:
            kwargs["out"] = tuple(self.unwrap(o) for o in out)
        result = getattr(ufunc, method)(*(self.unwrap(x) for x in inputs), **kwargs)
        return (out[0] if len(out) == 1 else out) if out is not None else self.wrap(result)

    def __array_function__(self, func, types, args, kwargs):
        raise TypeError(f"numpy.{func.__name__} called on an array on the graphics card")

    def __array__(self, dtype=None, copy=None):
        raise TypeError("Implicit conversion to a NumPy array is not allowed. Please use `.get()`")

    def get(self):
        return self._data.copy()

    def __getitem__(self, key):
        return self.wrap(self._data[self.unwrap(key)])

    def __setitem__(self, key, value):
        self._data[self.unwrap(key)] = self.unwrap(value)

    def __len__(self):
        return len(self._data)

    def __int__(self):
        return int(self._data)

    def __float__(self):
        return float(self._data)

    def __bool__(self):
        return bool(self._data)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        attr = getattr(self._data, name)
        if callable(attr):
            return lambda *a, **k: self.wrap(attr(*self.unwrap(a), **{n: self.unwrap(v) for n, v in k.items()}))
        return self.wrap(attr) if isinstance(attr, np.ndarray) else attr


class _FakeCupy:
    """NumPy dressed up as CuPy, so the graphics-card code path can run without a card.
    Its arrays are _OnCard: only asarray takes NumPy arrays, and only .get() gives them back."""

    __version__ = "stand-in"

    def __init__(self):
        from types import SimpleNamespace
        runtime = SimpleNamespace(getDeviceCount=lambda: 1, getDeviceProperties=lambda i: {"name": b"Stand-in"},
                                  memGetInfo=lambda: (8 * 2**30, 8 * 2**30), runtimeGetVersion=lambda: 12000)
        self.cuda = SimpleNamespace(runtime=runtime)

    def __getattr__(self, name):
        attr = getattr(np, name)
        if isinstance(attr, type) or not callable(attr):        # dtypes such as float32, constants
            return attr
        host_ok = name in ("asarray", "array")

        def on_card(*args, **kwargs):
            args = _OnCard.unwrap(args, host_ok)
            kwargs = {k: _OnCard.unwrap(v, host_ok) for k, v in kwargs.items()}
            return _OnCard.wrap(attr(*args, **kwargs))
        return on_card


def test_card_stand_in_is_strict():
    """The stand-in refuses what CuPy refuses, so the test below means something."""
    cp = _FakeCupy()
    on_card, on_host = cp.arange(3), np.arange(3)
    for mistake in (lambda: on_card + on_host, lambda: np.asarray(on_card), lambda: np.sort(on_card),
                    lambda: cp.take(on_card, on_host), lambda: on_card[on_host], lambda: on_host[:] + on_card):
        with pytest.raises(TypeError):
            mistake()
    assert int((on_card * 2)[2]) == 4 and np.array_equal(cp.asarray(on_host).get(), on_host)


def test_graphics_card_code_path(monkeypatch):
    """The --gpu code path (one search, whole-field sort, no threads) with NumPy standing
    in for CuPy: same answers as one slate at a time, and gpu-check agrees."""
    from ffsim import backend

    monkeypatch.setattr(backend, "_cupy", lambda: _FakeCupy())
    candidates, fields, scores = problem(5)
    game = contest(100_000, 20_000)
    want, want_pay = evaluate_one_slate_at_a_time(candidates, fields, scores, game, chunk=64, keep_payouts=True)
    backend.use("gpu")
    try:
        assert backend.xp() is not np
        got, got_pay = evaluate(candidates, fields, scores, game, chunk=64, keep_payouts=True)
    finally:
        backend.use("cpu")
    pd.testing.assert_frame_equal(got, want, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(got_pay, want_pay, rtol=1e-6, atol=1e-4)
    lines = []
    assert backend.check(slates=60, log=lines.append)
    assert "Same answers on both" in lines[-1] and backend.device() == "cpu"
