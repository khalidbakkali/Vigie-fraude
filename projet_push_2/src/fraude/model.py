"""Modèle enregistré : score, niveau et explication."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fraude.features import CATEGORICAL, FEATURES, LABELS

LEVELS = ["faible", "moyen", "eleve", "critique"]


@dataclass
class FraudModel:
    name: str
    version: str
    pipeline: object
    thresholds: dict[str, float]
    medians: dict
    typical: dict  # opération légitime habituelle, point de comparaison des explications

    def score(self, x: pd.DataFrame) -> np.ndarray:
        """Score de risque entre 0 et 100. Il classe les opérations, ce n'est pas une probabilité calibrée."""
        return 100 * self.pipeline.predict_proba(x[FEATURES])[:, 1]

    def levels(self, score: np.ndarray) -> np.ndarray:
        return np.array(LEVELS)[np.searchsorted([self.thresholds[k] for k in LEVELS[1:]], score, "right")]

    def explain(self, x: pd.DataFrame, top: int = 5) -> list[list[dict]]:
        """Points de score perdus quand une variable reprend sa valeur habituelle."""
        if x.empty:
            return []
        base = self.score(x)
        effects = np.column_stack([base - self.score(x.assign(**{c: self.typical[c]})) for c in FEATURES])
        order = np.argsort(-np.abs(effects), axis=1)[:, :top]
        return [
            [
                {
                    "facteur": LABELS[FEATURES[j]],
                    "valeur": str(row[FEATURES[j]]) if FEATURES[j] in CATEGORICAL else f"{row[FEATURES[j]]:.3g}",
                    "effet": round(float(effects[i, j]), 2),
                }
                for j in order[i]
            ]
            for i, row in enumerate(x[FEATURES].to_dict("records"))
        ]
