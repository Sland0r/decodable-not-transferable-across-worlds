"""Datasets: label taxonomies, latent loading, and Retro collection.

The two evaluation datasets disagree about almost everything — Retro is
single-label over 4 actions, P2P is multi-label over 10 keys — so the taxonomy
module is the single place that difference is declared, and everything
downstream branches on it rather than re-deriving it.
"""
