"""Default nuisance learner: a stack of an additive spline model and gradient boosting.

The spline-ridge member fits smooth, additive structure (like a GAM); boosting picks up
interactions and thresholds. A non-negative linear blend, chosen by internal 3-fold CV,
decides how much of each to use. In our simulations this beat boosting alone by a wide margin,
mainly because boosted trees approximate smooth dose-confounder relationships with steps, and
those steps turn into extreme weights in the dose density.
"""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              StackingClassifier, StackingRegressor)
from sklearn.linear_model import LinearRegression, LogisticRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler


def outcome_model_for(binary, categorical_features=None, n_jobs=None, random_state=0):
    """The default outcome model: :func:`default_model`, or for a 0/1 outcome a
    :class:`ProbabilityRegressor` around :func:`default_classifier`."""
    if binary:
        return ProbabilityRegressor(default_classifier(n_jobs=n_jobs, random_state=random_state,
                                                       categorical_features=categorical_features))
    return default_model(categorical_features, n_jobs=n_jobs, random_state=random_state)


def default_model(categorical_features=None, n_knots=5, max_iter=500, learning_rate=0.05, cv=2, n_jobs=None,
                  random_state=0):
    """Spline-ridge and boosting stack, the default for every nuisance model.

    Used for the outcome model and for the dose mean and scale models. The
    spline member imputes missing values with the column mean; boosting
    handles NaN natively. Boosting stops early once a 10% validation split
    stops improving, so ``max_iter`` is a ceiling.

    Parameters
    ----------
    categorical_features : list of int, optional
        Column indices to one-hot encode in the spline member and treat as
        categorical in boosting (e.g. group codes). Other columns get cubic
        B-splines.
    n_knots : int, default 5
        Knots per spline.
    max_iter : int, default 500
        Maximum boosting iterations.
    learning_rate : float, default 0.05
        Boosting learning rate.
    cv : int, default 2
        Folds used to choose the blend. 2 was as accurate as 3 in our
        simulations and a third faster.
    n_jobs : int, optional
        Fit the two members in parallel (passed to ``StackingRegressor``).
    random_state : int, default 0
        Seed for boosting.

    Returns
    -------
    sklearn.ensemble.StackingRegressor
    """
    cat = list(categorical_features) if categorical_features is not None else []
    if cat:
        pre = _SplineOneHot(cat, n_knots)
    else:
        pre = make_pipeline(SimpleImputer(), StandardScaler(), SplineTransformer(n_knots=n_knots, degree=3))
    gam = make_pipeline(pre, RidgeCV(alphas=np.logspace(-3, 3, 13)))
    hgb = HistGradientBoostingRegressor(max_iter=max_iter, learning_rate=learning_rate, early_stopping=True,
                                        n_iter_no_change=10, validation_fraction=0.1, random_state=random_state,
                                        categorical_features=cat or None)
    return StackingRegressor([("gam", gam), ("hgb", hgb)], final_estimator=LinearRegression(positive=True),
                             cv=cv, n_jobs=n_jobs)


class _SplineOneHot(ColumnTransformer):
    """B-splines on numeric columns, one-hot on categorical ones; numeric columns found at fit time."""

    def __init__(self, cat, n_knots=5):
        self.cat = cat
        self.n_knots = n_knots
        super().__init__([])

    def fit_transform(self, X, y=None, **kw):
        self._set_transformers(X)
        return super().fit_transform(X, y, **kw)

    def fit(self, X, y=None, **kw):
        self._set_transformers(X)
        return super().fit(X, y, **kw)

    def _set_transformers(self, X):
        num = [j for j in range(np.asarray(X).shape[1]) if j not in self.cat]
        self.transformers = [
            ("spl", make_pipeline(SimpleImputer(), StandardScaler(), SplineTransformer(n_knots=self.n_knots, degree=3)), num),
            ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False), self.cat)]


def default_classifier(n_knots=5, max_iter=500, learning_rate=0.05, cv=2, n_jobs=None, random_state=0,
                       categorical_features=None):
    """Spline logistic regression + boosting, blended by a logistic regression on their
    out-of-fold probabilities. Used by DiscreteGPS for the probability of each dose level, and
    (wrapped in :class:`ProbabilityRegressor`) as the outcome model for a binary outcome.
    ``categorical_features`` are one-hot encoded in the logistic member and native in boosting."""
    cat = list(categorical_features) if categorical_features is not None else []
    pre = _SplineOneHot(cat, n_knots) if cat else make_pipeline(
        SimpleImputer(), StandardScaler(), SplineTransformer(n_knots=n_knots, degree=3))
    logit = make_pipeline(pre, LogisticRegression(C=1.0, max_iter=2000))
    hgb = HistGradientBoostingClassifier(max_iter=max_iter, learning_rate=learning_rate, early_stopping=True,
                                         n_iter_no_change=10, validation_fraction=0.1, random_state=random_state,
                                         categorical_features=cat or None)
    return StackingClassifier([("logit", logit), ("hgb", hgb)], final_estimator=LogisticRegression(max_iter=2000),
                              stack_method="predict_proba", cv=cv, n_jobs=n_jobs)


class ProbabilityRegressor(RegressorMixin, BaseEstimator):
    """Use a classifier as the outcome model for a 0/1 outcome: ``predict`` returns P(Y = 1).

    The doubly robust pipeline needs E[Y | X, A]; for a binary outcome that is a
    probability, best learned by a classifier, which keeps it inside [0, 1].

    Parameters
    ----------
    classifier : sklearn classifier, optional
        Any classifier with ``predict_proba``. Default :func:`default_classifier`.
    """

    def __init__(self, classifier=None):
        self.classifier = classifier

    def fit(self, X, y):
        """Fit the classifier to a 0/1 outcome.

        Parameters
        ----------
        X : array-like
            Features.
        y : array-like
            Outcome, 0 or 1.

        Returns
        -------
        ProbabilityRegressor
            self.
        """
        y = np.asarray(y, float)
        if not np.all(np.isin(y, (0.0, 1.0))):
            raise ValueError("ProbabilityRegressor needs a 0/1 outcome.")
        self.constant_ = None
        if len(np.unique(y)) < 2:                 # a fold with one class: predict its share
            self.constant_ = float(y.mean())
            return self
        clf = self.classifier if self.classifier is not None else default_classifier()
        self.classifier_ = clone(clf).fit(X, y.astype(int))
        self.pos_ = int(np.flatnonzero(self.classifier_.classes_ == 1)[0])
        return self

    def predict(self, X):
        """P(Y = 1) for each row.

        Parameters
        ----------
        X : array-like
            Features.

        Returns
        -------
        ndarray
        """
        if self.constant_ is not None:
            return np.full(len(X), self.constant_)
        return self.classifier_.predict_proba(X)[:, self.pos_]
