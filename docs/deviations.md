# Deviations

Each entry links to the manuscript location it touches and states why the release departs from a
literal transcription.

## D1 — VerSe access identifiers corrected
Manuscript Sec. IV.A prints two OSF identifiers for VerSe that did not resolve when checked. The
canonical, reachable VerSe 2020 locations are used instead: https://osf.io/t98fz/ and
https://github.com/anjany/verse (CC BY-SA 4.0). SPIDER (https://zenodo.org/records/10159290) and
CTSpine1K (https://github.com/MIRACLE-Center/CTSpine1K) resolved as printed.

## D2 — Dataset integration
NIfTI reading utilities are available, but dataset-specific training and evaluation adapters have not been connected.

## D3 — Pretrained backbones are optional
The manuscript describes ImageNet and BioClinicalBERT initialization. The current implementation does not load these pretrained weights; its text encoder uses a fixed embedding table.

## D4 — Segmentation loss sign
Eq. (25) is written as `1 - Dice - sum q log p`. With one-hot targets `-sum q log p` is the
cross-entropy, so the term is implemented as the additive combination `(1 - Dice) + cross_entropy`
in `twinvlm/bezel/terms.py`, the standard reading of a Dice-plus-cross-entropy segmentation loss.

## D5 — Deformation regularisation initialisation
Eq. (24) couples the deformation field to the total loss only through the smoothness term
`gamma * L_smooth` (Eq. 18). The deformation network is not zero-initialised, so the field carries a
non-degenerate signal from the first step and its gradient is well defined; this matches the
intent of Eq. (18) acting as a regulariser rather than a hard constraint.
