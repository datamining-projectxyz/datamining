
"""Datamining project package."""

from .data.loader import load_books, load_interactions, load_reviews
from .data.preprocessing import (
    clean_text,
    per_user_train_test_split,
    prepare_books,
    prepare_interactions,
)
from .models.classifier import ContentBasedRecommender
from .models.evaluator import (
    average_precision_at_k,
    evaluate_recommender,
    mean_average_precision,
    precision_at_k,
    recall_at_k,
)

__all__ = [
    "ContentBasedRecommender",
    "average_precision_at_k",
    "clean_text",
    "evaluate_recommender",
    "load_books",
    "load_interactions",
    "load_reviews",
    "mean_average_precision",
    "per_user_train_test_split",
    "precision_at_k",
    "prepare_books",
    "prepare_interactions",
    "recall_at_k",
]
