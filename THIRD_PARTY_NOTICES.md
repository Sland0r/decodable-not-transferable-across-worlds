# Third-party notices

This repository's own code is MIT-licensed (see `LICENSE`). It depends on, but
does not redistribute, the code, model weights, emulator and datasets below. The
one exception is `configs/RetroAct.csv`, which is a modified copy of an MIT-licensed
annotation file (see the last section).

## Code and model weights

| Component | Source | Version used | License | How it is obtained |
|---|---|---|---|---|
| AdaWorld (code) | https://github.com/Little-Podi/AdaWorld | `fe3701e607d025376b54aad28d04121f592ddbb3` | Apache-2.0 | `scripts/fetch_upstream.sh` |
| AdaWorld LAM checkpoint | https://huggingface.co/Little-Podi/AdaWorld (`lam.ckpt`) | `ae42b514c30fe80d9384528dcdd0f19e8d8a3909` | Apache-2.0 | `scripts/fetch_checkpoints.sh` |
| Olaf-World (code) | https://github.com/showlab/Olaf-World | `3729342d42722e8c2d3ac8db2bc5f53c09d30d08` | MIT, (c) 2026 Show Lab | `scripts/fetch_upstream.sh` |
| Olaf-World LAM checkpoints | https://huggingface.co/YuxinJ/Olaf-World (`lam/lam.ckpt`, `lam/lam_vjepa_align.ckpt`) | `9bc978f2079f51fa21ffd8a3b4640d8680c0a76b` | Apache-2.0 | `scripts/fetch_checkpoints.sh` |
| VideoFlexTok (code) | https://github.com/apple-aiml-research/ml-videoflextok | `4fd72ec0c0c8c05f879012cce285d5a14c81920f` | Apple/EPFL Sample Code License v1.1, **non-commercial use only** | `scripts/fetch_upstream.sh` |
| VideoFlexTok weights | https://huggingface.co/EPFL-VILAB/videoflextok_d18_d28 | `b08f2d168ce208b54b15e55d427ca1fb5910168c` | Apache-2.0 (per the model card) | downloaded on first use |
| Stable-Retro | https://github.com/Farama-Foundation/stable-retro (PyPI `stable-retro`) | `>=0.9.1` | MIT; the bundled emulator cores carry their own licenses (GPLv2 for several, non-commercial for Genesis Plus GX and Snes9x) | `pip install -e '.[retro]'` |

The VideoFlexTok code license restricts use to non-commercial purposes. Code in
this repository that calls it remains MIT-licensed, but anyone running the
VideoFlexTok extraction is bound by that license.

`atomic_action/extract/videoflextok_to_latents.py` re-implements the finite
scalar quantization (FSQ) index-to-code mapping of Mentzer et al., "Finite Scalar
Quantization: VQ-VAE Made Simple" (ICLR 2024), as used by VideoFlexTok.

## Data

| Dataset | Source | Version used | License | Notes |
|---|---|---|---|---|
| Open Pixels2Play (P2P) | https://huggingface.co/datasets/elefantai/p2p-full-data | `1553d6b8190d270dcd256528ffa2066098225dba` | "Modified MIT", (c) 2026 Elefant AI (dataset card) | Fetched by `atomic-action download-p2p`. The gameplay footage remains the property of the game publishers; the card asks users to keep the attribution notice and to comply with the publishers' terms. This repository ships only the list of session ids (`configs/p2p_sessions.txt`). |
| Retro game ROMs | not distributed | | | Import legally obtained ROMs into stable-retro (`python -m retro.import <dir>`); see `docs/DATA.md`. |

## GenieRedux and RetroAct

The Retro corpus of the paper was collected with the random-action agent of
GenieRedux (https://github.com/insait-institute/GenieRedux, MIT,
(c) 2022 Nedko Savov, INSAIT, Sofia University). The controller, button
remapping, frame preprocessing and output layout of
`atomic_action/data/generate_retro.py` are adapted from it.

`configs/RetroAct.csv` derives from GenieRedux's
`data_generation/annotations/RetroAct_v0.1.csv` (commit
`bc80fe43c8370fd79ac5f9fc1719c65c52e294db`). Changes: the `tags` column is split
into `view`, `motion` and `genre`; one game (`IncredibleHulk-Snes`) is dropped;
and the columns `camera`, `RIGHT`, `LEFT`, `UP`, `DOWN`, `ACTION_PRIMARY`,
`ACTION_SECONDARY`, `blinking` and `delayed` were annotated by the authors of
this repository. The original notice:

```
MIT License

Copyright (c) 2022 Nedko Savov, INSAIT, Sofia University

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
