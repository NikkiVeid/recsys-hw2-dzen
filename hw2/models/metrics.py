"""Персональная выдача, исключения и метрики. Индексация рангов с единицы."""
import numpy as np
import pandas as pd
from scipy import sparse
from .graph import top_indices
from .ranking import ranked


def dcg_weights(k):
    return 1.0 / np.log2(np.arange(2, k + 2))


def metrics(hits, n_targets, k):
    """IDCG берётся по всем доступным целям. Недостающие позиции дают 0."""
    assert (n_targets > 0).all() and hits.shape[1] >= k
    weights = dcg_weights(k)
    ideal = np.cumsum(weights)[np.minimum(n_targets, k) - 1]
    ndcg = np.einsum("ij,j->i", hits[:, :k], weights) / ideal
    recall = hits[:, :k].sum(axis=1) / n_targets
    return ndcg, recall


def eligible(anchors, seen, targets, total_targets):
    """Убираем известные статьи и пользователей без опор или доступных целей."""
    clean = targets - targets.multiply(seen)
    clean.eliminate_zeros()
    active = anchors.getnnz(axis=1) > 0
    n = clean.getnnz(axis=1)
    users = np.flatnonzero(active & (n > 0))
    log = {
        "Пользователи": len(active),
        "Без опор": int((~active).sum()),
        "С опорой, без целей": int((active & (n == 0)).sum()),
        "В оценке": len(users),
        "Все цели": total_targets,
        "Вне каталога": total_targets - targets.nnz,
        "Уже известны": targets.nnz - clean.nnz,
        "Без опоры": int(n[~active].sum()),
        "Цели в оценке": int(n[users].sum()),
    }
    assert log["Вне каталога"] + log["Уже известны"] + log["Без опоры"] + n[users].sum() == total_targets
    assert log["Без опор"] + log["С опорой, без целей"] + len(users) == len(active)
    return users, clean, log


def recommend(anchors, seen, ids, keep, scores, k, block=256):
    """Сумма оценок всех опор для каждого j. Удаляем известное до отсечения top-k."""
    a, col = np.nonzero(keep)
    n = len(ids)
    assert np.all(ids[a, col] >= 0)
    graph = sparse.csr_matrix((scores[a, col], (a, ids[a, col])), shape=(n, n))
    out = np.full((anchors.shape[0], k), -1, dtype=np.int32)
    for start in range(0, anchors.shape[0], block):
        s = slice(start, start + block)
        value = (anchors[s] @ graph).toarray()
        value[seen[s].nonzero()] = 0
        for offset, row in enumerate(value):
            best = top_indices(row, k)
            best = best[row[best] > 0]
            out[start + offset, :len(best)] = best
    return out


def popular(anchors, seen, k):
    order = np.argsort(-np.asarray(anchors.sum(axis=0)).ravel(), kind="stable")
    # Не более max_seen удалений до первой десятки.
    order = order[:k + int(seen.getnnz(axis=1).max())]
    available = ~seen[:, order].astype(bool).toarray()
    return np.array([order[row][:k] for row in available], dtype=np.int32)


def evaluate(recs, users, targets, seen, k):
    """Один вектор метрик на метод, в фиксированном порядке пользователей."""
    top = recs[users, :k]
    mask = top >= 0
    assert np.all((np.diff(np.sort(top, axis=1), axis=1) != 0) |
                  (np.sort(top, axis=1)[:, 1:] < 0))
    index = (users[:, None], top.clip(min=0))
    assert not (seen[index].toarray().astype(bool) & mask).any()
    hits = targets[index].toarray().astype(bool) & mask
    counts = targets.getnnz(axis=1)[users]
    ndcg, recall = metrics(hits, counts, k)
    return pd.DataFrame({f"NDCG@{k}": ndcg, f"Recall@{k}": recall,
                         "Длина": mask.sum(axis=1), "Попадания": hits.sum(axis=1)},
                        index=users)


def grouped_ndcg(anchors, valid_pos, valid_obs, ids, keep, scores, k=10, block=256):
    """Один набор оценённых кандидатов для всех методов внутри каждой группы.

    valid_obs содержит только допустимые для сравнения оценки на валидации.
    """
    orders = {name: ranked(ids, values, keep) for name, values in scores.items()}
    names = list(orders)
    sums = np.zeros((2, len(names)))
    counts = np.zeros(3, dtype=np.int64)
    weights = dcg_weights(k)
    ideal = np.r_[0., weights.cumsum()]
    for start in range(0, anchors.shape[0], block):
        s = slice(start, start + block)
        u, a = anchors[s].nonzero()
        j = ids[a].clip(min=0)
        observed = valid_obs[s].astype(bool).toarray()[u[:, None], j]
        observed &= keep[a]
        positive = valid_pos[s].astype(bool).toarray()[u[:, None], j] & observed
        size, n = observed.sum(axis=1), positive.sum(axis=1)
        good = n > 0
        mixed = (size > n) & good
        counts += [len(a), good.sum(), mixed.sum()]
        a = a[good]
        for col, name in enumerate(names):
            perm = orders[name][a]
            judged = np.take_along_axis(observed[good], perm, axis=1)
            truth = np.take_along_axis(positive[good], perm, axis=1)
            pos = np.cumsum(judged, axis=1)
            row, idx = np.nonzero(truth & (pos <= k))
            dcg = np.bincount(row, weights=weights[pos[row, idx] - 1], minlength=len(a))
            result = dcg / ideal[np.minimum(n[good], k)]
            sums[:, col] += [result.sum(), result[mixed[good]].sum()]
    if counts[2] == 0:
        raise ValueError("Нет групп с положительными и отрицательными оценками")
    table = pd.DataFrame((sums / counts[1:, None]).T, index=names,
                         columns=[f"NDCG@{k} · есть цель", f"NDCG@{k} · оба класса"])
    return table, counts


def paired_interval(diff, seed, draws=1000):
    """Процентильный bootstrap по пользователям, парные разности."""
    rng = np.random.default_rng(seed)
    mean = np.array([rng.choice(diff, len(diff)).mean() for _ in range(draws)])
    return np.r_[np.mean(diff), np.quantile(mean, [.025, .975])]
