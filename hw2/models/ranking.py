"""Релевантность пары статей и условная вероятность интереса к кандидату."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier


def booster(seed, rounds, leaves):
    return HistGradientBoostingClassifier(
        loss="log_loss", learning_rate=0.10, max_iter=rounds,
        max_leaf_nodes=leaves, min_samples_leaf=40, l2_regularization=1.0,
        max_bins=128, early_stopping=False, random_state=seed
    )


def as_lists(ids, scores):
    out = np.zeros_like(ids, dtype=np.float32)
    out[ids >= 0] = scores
    return out


def relevance(ids, x, labels, seed, folds=3, rounds=50):
    """Каждая опора оценивается моделью, которая не видела её ни с одной стороны."""
    split = np.random.default_rng(seed).permutation(len(ids)) % folds
    a = np.nonzero(ids >= 0)[0]
    b = ids[ids >= 0]
    score = np.empty(len(a), dtype=np.float32)
    for k in range(folds):
        held = split[a] == k
        train = (~held) & (split[b] != k)
        assert not np.intersect1d(a[held], np.r_[a[train], b[train]]).size
        model = booster(seed + k, rounds, leaves=15)
        model.fit(x[train], labels[train])
        score[held] = model.predict_proba(x[held])[:, 1]
    return as_lists(ids, score)


def ranked(ids, score, keep):
    """Номера столбцов, упорядоченные по убыванию оценки, затем по id."""
    return np.lexsort((ids, -np.where(keep, score, -np.inf)), axis=1)


def shortlist(ids, rel, fraction):
    valid = ids >= 0
    order = ranked(ids, rel, valid)
    length = np.ceil(valid.sum(axis=1) * fraction).astype(int)
    keep = np.zeros_like(valid)
    np.put_along_axis(keep, order, np.arange(ids.shape[1]) < length[:, None], axis=1)
    assert (keep <= valid).all()
    return keep


def edge_counts(anchors, targets, ids, block=384):
    """Число пользователей с опорой i и откликом на j. Только пары из списков."""
    anchors = anchors.astype(np.float32)
    result = np.zeros(ids.shape, dtype=np.float32)
    for start in range(0, len(ids), block):
        s = slice(start, start + block)
        counts = (anchors[:, s].T.tocsr() @ targets).toarray()
        result[s] = np.take_along_axis(counts, ids[s].clip(min=0), axis=1)
    result[ids < 0] = 0
    return result


def attraction(ids, keep, x, rel, pos_count, neg_count, seed, rounds):
    """Сжатие одинаковых строк (i, j, y) с весом, равным числу наблюдений."""
    valid = ids >= 0
    inputs = np.column_stack([x, rel[valid]])[keep[valid]]
    pos, neg = pos_count[keep], neg_count[keep]
    assert np.all(pos >= 0) and np.all(neg >= 0) and min(pos.sum(), neg.sum()) > 0
    select = np.r_[np.flatnonzero(pos), np.flatnonzero(neg)]
    y = np.r_[np.ones(np.count_nonzero(pos)), np.zeros(np.count_nonzero(neg))]
    weights = np.r_[pos[pos > 0], neg[neg > 0]]
    model = booster(seed, rounds, leaves=23)
    model.fit(inputs[select], y, sample_weight=weights / weights.mean())
    score = np.zeros(ids.shape, dtype=np.float32)
    score[keep] = model.predict_proba(inputs)[:, 1]
    return score
