"""Compatibility imports for pipelines saved before the package split."""

from film_recommendations.ml.specs import (
    MODEL_BUILDERS,
    AdaptivePCA,
    AdaptiveTruncatedSVD,
    build_hgb_hybrid_pipeline,
    build_ridge_embedding_pipeline,
    build_ridge_hybrid_pipeline,
    build_ridge_metadata_pipeline,
)

__all__ = [
    "MODEL_BUILDERS",
    "AdaptivePCA",
    "AdaptiveTruncatedSVD",
    "build_hgb_hybrid_pipeline",
    "build_ridge_embedding_pipeline",
    "build_ridge_hybrid_pipeline",
    "build_ridge_metadata_pipeline",
]
