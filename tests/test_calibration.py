import numpy as np
from sklearn.linear_model import LogisticRegression

from pathwarrant.calibration import Calibrator, threshold_for

RNG = np.random.default_rng(1)
X = RNG.normal(size=(300, 3))
Y = (X[:, 0] + RNG.normal(size=300) > 0).astype(int)


def test_matches_sklearn():
    ours = Calibrator.fit("abc", X, Y).predict(X)
    z = (X - X.mean(0)) / X.std(0)
    theirs = LogisticRegression(C=1.0, tol=1e-8).fit(z, Y).predict_proba(z)[:, 1]
    assert np.allclose(ours, theirs, atol=1e-4)


def test_round_trip(tmp_path):
    c = Calibrator.fit("abc", X, Y)
    c.save(tmp_path / "c.json", threshold=0.4)
    again, extra = Calibrator.load(tmp_path / "c.json")
    assert np.allclose(c.predict(X), again.predict(X)) and extra["threshold"] == 0.4


def test_threshold_respects_budget():
    p = np.linspace(0, 1, 300)
    t = threshold_for(Y, p, 0.2)
    assert (p[Y == 0] >= t).mean() <= 0.2
