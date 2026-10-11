"""Reproduction code for "Decodable, Not Transferable: Latent Actions Across Worlds".

An empirical audit of whether latent action models encode transferable action
semantics or, as the paper finds, action information that is decodable inside a
known environment but does not transfer to unseen ones.

The package is organised as a four-stage pipeline (collect, extract, analyse,
render); see ``docs/REPRODUCTION.md`` for the artifact-to-command map.

``data``       stage 1: label taxonomies, the unified latent loader, Retro
               collection and the P2P download
``extract``    stage 2: raw episodes -> latent actions, one module per encoder
``models``     the top-k sparse autoencoder
``analysis``   stage 3: structure, probes, entanglement, visual prediction, SAE
``figures``    stage 4: every computed figure in the paper
``report``     stage 4: table rendering and the published reference values
``reproduce``  the command chain behind every table and figure
"""

__version__ = "1.0.0"
