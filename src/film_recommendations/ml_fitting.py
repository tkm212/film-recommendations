"""Compatibility imports for pipelines saved before the package split."""

from film_recommendations.ml.fitting import (
    _identity,  # noqa: F401
    _split_on_pipe,  # noqa: F401
    build_pipeline,
    create_transformed_features,
    cross_validate_predictions,
    evaluate_rating_predictions,
    fit_pipeline,
    make_predictions,
    split_train_test,
)

__all__ = [
    "build_pipeline",
    "create_transformed_features",
    "cross_validate_predictions",
    "evaluate_rating_predictions",
    "fit_pipeline",
    "make_predictions",
    "split_train_test",
]
