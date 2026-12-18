"""Загрузка Дзена и воспроизводимое разбиение без временных меток."""
import csv
import gzip
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse


@dataclass
class Feedback:
    pos: sparse.csr_matrix
    obs: sparse.csr_matrix

    def restrict(self, cols):
        return Feedback(self.pos[:, cols], self.obs[:, cols])

    def subset(self, users):
        return Feedback(self.pos[users], self.obs[users])

    def __add__(self, other):
        assert self.obs.multiply(other.obs).nnz == 0
        return Feedback(self.pos + other.pos, self.obs + other.obs)

    def summary(self):
        return {"Пользователи": int((self.obs.getnnz(axis=1) > 0).sum()),
                "Статьи": int((self.obs.getnnz(axis=0) > 0).sum()),
                "Оценки": self.obs.nnz, "Единицы": self.pos.nnz,
                "Нули": self.obs.nnz - self.pos.nnz}


def from_rows(rows, n_items):
    sizes = np.fromiter((len(x) for x in rows), dtype=np.int64)
    offsets = np.r_[0, sizes.cumsum()]
    ids = np.concatenate(rows)
    matrix = sparse.csr_matrix((np.ones(len(ids), np.int8), ids, offsets),
                               shape=(len(rows), n_items))
    matrix.sort_indices()
    assert matrix.has_canonical_format
    return matrix


def split(train, seed, fractions):
    """Фиксируем размеры частей по длине истории и перемешиваем внутри пользователя."""
    assert np.isclose(sum(fractions), 1)
    rng = np.random.default_rng(seed)
    obs = train.obs
    assignment = np.empty(obs.nnz, dtype=np.int8)
    cuts = np.cumsum([0., *fractions])
    for lo, hi in zip(obs.indptr[:-1], obs.indptr[1:]):
        bounds = np.rint(cuts * (hi - lo)).astype(int)
        part = np.repeat(np.arange(len(fractions)), np.diff(bounds))
        rng.shuffle(part)
        assignment[lo:hi] = part
    parts = []
    for index in range(len(fractions)):
        seen = obs.copy()
        seen.data[assignment != index] = 0
        seen.eliminate_zeros()
        parts.append(Feedback(seen.multiply(train.pos).tocsr(), seen))
    assert sum(p.obs.nnz for p in parts) == obs.nnz
    assert sum(p.pos.nnz for p in parts) == train.pos.nnz
    return parts


def read_explicit(folder):
    """Потоковое чтение двух словарей на пользователя без загрузки текстов статей."""
    folder = Path(folder)
    meta = pd.read_csv(folder / "item_meta.gz", usecols=["itemId", "title"],
                       dtype=str, keep_default_na=False).sort_values("itemId")
    assert meta.itemId.is_unique
    mapping = {item: j for j, item in enumerate(meta.itemId)}
    seen_users = set()
    rows = {key: ([], []) for key in ("trainRatings", "testRatings")}
    csv.field_size_limit(128 * 1024**2)
    with gzip.open(folder / "user_ratings.gz", "rt", encoding="utf-8", newline="") as src:
        for record in csv.DictReader(src):
            assert record["userId"] not in seen_users
            seen_users.add(record["userId"])
            for key, (positives, observed) in rows.items():
                # Строковые ключи содержат только цифры и возможный знак минус.
                ratings = json.loads(record[key].replace("'", '"'))
                if not set(ratings.values()) <= {0, 1}:
                    raise ValueError("Ожидаются бинарные оценки")
                idx = np.fromiter((mapping[i] for i in ratings), dtype=np.int32)
                pos = np.fromiter(ratings.values(), dtype=bool)
                observed.append(idx)
                positives.append(idx[pos])

    def build(key):
        pos, obs = rows.pop(key)
        return Feedback(from_rows(pos, len(meta)), from_rows(obs, len(meta)))

    train, test = build("trainRatings"), build("testRatings")
    stats = {"Строк пользователей": len(seen_users), "Статей в метаданных": len(meta),
             "Оценок в trainRatings": train.obs.nnz, "Оценок в testRatings": test.obs.nnz}
    return meta.title.to_numpy(), train, test, stats


def catalog(history, size):
    """Выбор столбцов определяется только положительными оценками в H."""
    popularity = history.pos.getnnz(axis=0)
    order = np.argsort(-popularity, kind="stable")
    chosen = order[:size]
    return np.sort(chosen[popularity[chosen] > 0])
