"""Переранжирование общего пула из M кандидатов для каждого пользователя."""
import numpy as np
from scipy import sparse
from .ranking import booster


def user_split(n, seed):
    """Пользователь не может размечать и пару, и выход финальной модели."""
    personal = np.random.default_rng(seed).permutation(n) % 5 == 0
    return np.flatnonzero(~personal), np.flatnonzero(personal)


def edge_matrix(ids, keep, scores):
    row, col = np.nonzero(keep)
    data = scores[row, col].astype(np.float32)
    return sparse.csr_matrix((data, (row, ids[row, col])), shape=(len(ids), len(ids)))


def lookup(matrix, items):
    """Извлекаем значения на позициях пула. -1 обозначает пустое место."""
    rows = np.arange(len(items))[:, None]
    return matrix[rows, items.clip(min=0)].toarray()


def aggregate(history, pool, graph, block=512):
    """Суммируем сигналы по опорам, не сохраняя полную матрицу user × item."""
    result = np.empty(pool.shape, dtype=np.float32)
    for start in range(0, len(pool), block):
        s = slice(start, start + block)
        values = (history[s] @ graph).toarray()
        result[s] = np.take_along_axis(values, pool[s].clip(min=0), axis=1)
    return result


def signals(history, pool, ids, keep, walk, rel, attr, item_stats):
    """Для каждого попадания в пул учитываем поддержку из лайков и нулей."""
    likes = history.pos
    dislikes = history.obs - likes
    links = edge_matrix(ids, keep, np.ones_like(walk))
    graph = edge_matrix(ids, keep, walk)
    count = aggregate(likes, pool, links)
    bad = aggregate(dislikes, pool, links)
    rel_sum = aggregate(likes, pool, edge_matrix(ids, keep, rel))
    attr_sum = aggregate(likes, pool, edge_matrix(ids, keep, attr))
    data = {
        "rel_sum": rel_sum, "attr_sum": attr_sum,
        "attr_mean": attr_sum / np.maximum(count, 1),
        "votes": count, "zeros": bad, "balance": (count + 1) / (count + bad + 2),
        "rp3_sum": aggregate(likes, pool, graph),
        "rp3_zeros": aggregate(dislikes, pool, graph),
    }
    for key, values in item_stats.items():
        data[key] = values[pool.clip(min=0)].astype(np.float32)
    lengths = history.obs.getnnz(axis=1)
    rate = likes.getnnz(axis=1) / np.maximum(lengths, 1)
    for name, vec in (("user_count", lengths), ("user_rate", rate)):
        data[name] = np.broadcast_to(vec[:, None].astype(np.float32), pool.shape)
    return data


def fit_user(signals, pool, feedback, seed, rounds):
    judged = (pool >= 0) & lookup(feedback.obs, pool).astype(bool)
    y = lookup(feedback.pos, pool)[judged]
    x = np.column_stack([col[judged] for col in signals.values()])
    model = booster(seed, rounds, leaves=23)
    model.fit(x, y)
    return model, np.bincount(y, minlength=2)


def predict_user(model, signals, pool, block=2048):
    scores = np.zeros(pool.shape, dtype=np.float32)
    for start in range(0, len(pool), block):
        s = slice(start, start + block)
        valid = pool[s] >= 0
        if valid.any():
            features = np.column_stack([col[s][valid] for col in signals.values()])
            scores[s][valid] = model.predict_proba(features)[:, 1]
    return scores


def rerank(pool, scores, k):
    order = np.lexsort((pool, -np.where(pool >= 0, scores, -np.inf)), axis=1)
    return np.take_along_axis(pool, order[:, :k], axis=1)
