"""Diagonal moment-alignment adapter for simulated domain features."""

import json
import math


class DomainAdapter:
    def __init__(self):
        self.source_mean = None
        self.source_std = None
        self.target_mean = None
        self.target_std = None

    @staticmethod
    def _stats(rows):
        columns = list(zip(*rows))
        means = [sum(c) / len(c) for c in columns]
        stds = [
            max(math.sqrt(sum((x - m) ** 2 for x in c) / len(c)), 1e-6)
            for c, m in zip(columns, means)
        ]
        return means, stds

    def fit(self, source_rows, target_rows):
        self.source_mean, self.source_std = self._stats(source_rows)
        self.target_mean, self.target_std = self._stats(target_rows)
        return self

    def transform(self, row, domain):
        if self.source_mean is None:
            raise RuntimeError("Call fit before transform")
        if domain == "source":
            return list(row)
        if domain != "shifted":
            raise ValueError("domain must be source or shifted")
        return [
            self.source_mean[i]
            + ((row[i] - self.target_mean[i]) / self.target_std[i])
            * self.source_std[i]
            for i in range(len(row))
        ]

    def save(self, path):
        with open(path, "w") as f:
            json.dump({
                "source_mean": self.source_mean,
                "source_std": self.source_std,
                "target_mean": self.target_mean,
                "target_std": self.target_std,
            }, f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            data = json.load(f)
        obj = cls()
        for key, value in data.items():
            setattr(obj, key, value)
        return obj
