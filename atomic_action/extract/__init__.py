"""Stage 2: turn raw episodes into ``latent_actions.pt`` dumps, one per clip.

Every module here is a standalone entry point (``python -m
atomic_action.extract.<name>``) because the encoders have mutually incompatible
dependency stacks and run in separate environments.
"""

from __future__ import annotations
