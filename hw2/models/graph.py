"""Двушаговый переход по графу item → user → item и признаки его рёбер."""
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize


def top_indices(scores, k):
    """Точный top-k с детерминированным выбором на границе."""
    k = min(k, scores.size)
    if k == 0:
        return np.empty(0, dtype=np.int32)
    boundary = np.partition(scores, -k)[-k]
    high = np.flatnonzero(scores > boundary)
    equal = np.flatnonzero(scores == boundary)[:k - high.size]
    ids = np.r_[high, equal]
    return ids[np.lexsort((ids, -scores[ids]))]


def walk(positive, observed, width, beta, block=256):
    """RP3β при α=1. Храним только L лучших соседей каждой публикации.

    positive и observed — бинарные CSR (пользователи × статьи) из H.
    Пустые позиции таблицы соседей имеют id=-1 и не участвуют в расчётах.
    """
    likes = positive.astype(np.float32)
    n = likes.shape[1]
    degree = np.asarray(likes.sum(axis=0)).ravel()
    assert np.all(degree > 0) and n > width
    activity = np.asarray(likes.sum(axis=1)).ravel()
    step = sparse.diags(1 / np.maximum(activity, 1)) @ likes
    ids = np.full((n, width), -1, np.int32)
    values = np.zeros((n, width, 3), np.float32)
    for start in range(0, n, block):
        end = min(start + block, n)
        anchors = likes[:, start:end].T.tocsr()
        prob = (anchors @ step).toarray()
        prob /= degree[start:end, None]
        prob /= degree[None, :] ** beta
        prob[np.arange(end - start), np.arange(start, end)] = 0
        both = (anchors @ likes).toarray()
        shown = (anchors @ observed).toarray()
        for row, i in enumerate(range(start, end)):
            j = top_indices(prob[row], width)
            j = j[prob[row, j] > 0]
            ids[i, :len(j)] = j
            values[i, :len(j), :] = np.column_stack(
                [prob[row, j], both[row, j], shown[row, j]]
            )
    return ids, values


def pagerank(ids, weight, damping=0.85, tol=1e-8, max_iter=150):
    """PageRank на ориентированном i2i-графе с равномерным телепортом."""
    n = len(ids)
    i, r = np.nonzero(ids >= 0)
    adj = sparse.csr_matrix((weight[i, r].astype(float), (i, ids[i, r])), shape=(n, n))
    transition = normalize(adj, norm="l1", axis=1)
    dangling = adj.getnnz(axis=1) == 0
    prob = np.full(n, 1 / n)
    for _ in range(max_iter):
        walk_mass = transition.T @ prob + prob[dangling].sum() / n
        updated = (1 - damping) / n + damping * walk_mass
        if np.linalg.norm(updated - prob, ord=1) < tol:
            assert np.isclose(updated.sum(), 1)
            return updated
        prob = updated
    raise RuntimeError("PageRank не сошёлся")


def pair_cosine(matrix, a, b, block=20000):
    """Скалярные произведения нормированных строк, без матрицы n × n."""
    result = np.empty(len(a), dtype=np.float32)
    for first in range(0, len(a), block):
        s = slice(first, first + block)
        x, y = matrix[a[s]], matrix[b[s]]
        if sparse.issparse(x):
            result[s] = np.asarray(x.multiply(y).sum(axis=1)).ravel()
        else:
            result[s] = np.einsum("ij,ij->i", x, y)
    return result


def text_signals(titles, a, b, seed, components):
    """Два вида разметки по словам и независимое представление по символам."""
    words = TfidfVectorizer(token_pattern=r"(?u)\b\w{3,}\b", max_df=0.07,
                            sublinear_tf=True, dtype=np.float32).fit_transform(titles)
    encoder = TruncatedSVD(n_components=components, n_iter=5, random_state=seed)
    # Проверяем результат разложения явно, включая платформы с Accelerate.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        latent = normalize(encoder.fit_transform(words))
    assert np.isfinite(latent).all() and np.isfinite(encoder.components_).all()
    lexical = pair_cosine(words, a, b)
    semantic = pair_cosine(latent, a, b)
    grams = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=3,
                           max_df=0.12, dtype=np.float32).fit_transform(titles)
    return lexical, semantic, pair_cosine(grams, a, b)


def features(positive, observed, ids, values, titles, seed, components=64, damping=0.85):
    """Все поведенческие признаки вычисляются исключительно на истории H."""
    valid = ids >= 0
    a, rank = np.nonzero(valid)
    b = ids[valid]
    rp3, common, exposed = values[valid].T
    degree = np.asarray(positive.sum(axis=0)).ravel()
    count = np.asarray(observed.sum(axis=0)).ravel()
    rate = (degree + 10 * degree.sum() / count.sum()) / (count + 10)
    lexical, latent, chars = text_signals(titles, a, b, seed, components)
    centrality = pagerank(ids, values[:, :, 0], damping)
    data = {
        "pagerank": centrality[b],
        "char_cos": chars,
        "rp3": rp3,
        "cos": common / np.sqrt(degree[a] * degree[b]),
        "common": np.log1p(common),
        "p_j_given_i": common / degree[a],
        "p_i_given_j": common / degree[b],
        "co_rate": (common + 5 * rate[b]) / (exposed + 5),
        "anchor_likes": np.log1p(degree[a]),
        "item_likes": np.log1p(degree[b]),
        "item_seen": np.log1p(count[b]),
        "item_rate": rate[b],
        "rank": rank + 1,
    }
    return np.column_stack(list(data.values())).astype(np.float32), list(data), lexical, latent
