"""Matrix factorisation for implicit feedback, trained with alternating least squares.

Follows Hu, Koren and Volinsky, "Collaborative Filtering for Implicit Feedback
Datasets" (2008). Every user-movie pair is a training example: the target is 1
if the user interacted with the movie and 0 otherwise, and observed pairs get a
higher confidence ``1 + alpha``. With one side fixed, the other side has a
closed-form ridge regression solution per row, so the two sides are solved in
turn.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

from ..dataset import TrainData
from .base import Recommender


def solve_side(
    interactions: sparse.csr_matrix, fixed: np.ndarray, reg: float, alpha: float
) -> np.ndarray:
    """Solve for one side's factors while the other side (``fixed``) is held."""
    n_factors = fixed.shape[1]
    # The same for every row: contribution of all pairs at confidence 1.
    gram = fixed.T @ fixed + reg * np.eye(n_factors)
    solved = np.zeros((interactions.shape[0], n_factors))
    indptr, indices = interactions.indptr, interactions.indices
    for row in range(interactions.shape[0]):
        columns = indices[indptr[row] : indptr[row + 1]]
        if len(columns) == 0:
            continue
        observed = fixed[columns]
        lhs = gram + alpha * (observed.T @ observed)
        rhs = (1.0 + alpha) * observed.sum(axis=0)
        solved[row] = np.linalg.solve(lhs, rhs)
    return solved


class ImplicitALS(Recommender):
    name = "als"

    def __init__(
        self,
        factors: int = 32,
        reg: float = 1.0,
        alpha: float = 10.0,
        iterations: int = 15,
        feedback: str = "rated",
        seed: int = 0,
    ) -> None:
        super().__init__()
        if feedback not in ("rated", "liked"):
            raise ValueError("feedback must be 'rated' or 'liked'")
        self.factors = factors
        self.reg = reg
        self.alpha = alpha
        self.iterations = iterations
        self.feedback = feedback
        self.seed = seed

    def _fit(self, data: TrainData) -> None:
        by_user = (data.rated if self.feedback == "rated" else data.liked).tocsr()
        by_item = by_user.T.tocsr()
        rng = np.random.default_rng(self.seed)
        items = rng.normal(scale=0.1, size=(data.n_items, self.factors))
        for _ in range(self.iterations):
            users = solve_side(by_user, items, self.reg, self.alpha)
            items = solve_side(by_item, users, self.reg, self.alpha)
        self.user_factors = users.astype(np.float32)
        self.item_factors = items.astype(np.float32)
        norms = np.linalg.norm(self.item_factors, axis=1, keepdims=True)
        self.unit_items = self.item_factors / np.where(norms > 0, norms, 1.0)

    def item_scores(self, items: np.ndarray) -> np.ndarray:
        scores = self.unit_items[items] @ self.unit_items.T
        scores[np.arange(len(items)), items] = 0.0
        return scores

    def user_scores(self, users: np.ndarray) -> np.ndarray:
        return self.user_factors[users] @ self.item_factors.T
