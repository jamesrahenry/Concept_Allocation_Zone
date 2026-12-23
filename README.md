# Concept Allocation Zone

**Tracking How Concepts Form Across Transformer Depth**

*James Henry — March 2026 (README updated December 2026)*

> **Current version:** [arXiv:2605.24856](https://arxiv.org/abs/2605.24856) v2. It withdraws several earlier claims. `CAZ_Framework.md` in this repo is an earlier draft; where they differ, v2 is authoritative.

> **Note:** This repository was previously named *Concept Assembly Zone*. The rename reflects a terminology clarification: CAZes are layer-level **allocation events** — the model allocates geometric directions to serve concepts — not a sequential assembly process. The CAZ acronym is unchanged. The old repo ([Concept_Assembly_Zone](https://github.com/jamesrahenry/Concept_Assembly_Zone)) redirects here.

---

When does a transformer "know" something?

Not at the input — the token embedding is just a lookup. Not at the output — by then the decision is made. Somewhere in the middle, the model allocates geometric directions in its residual stream to serve concepts. The **Concept Allocation Zone (CAZ)** is where that happens.

A CAZ is not a concept. It is a layer-level event where the model's geometry expresses influence to serve one or more concepts. Multiple concepts can share a CAZ, and a single concept typically participates in multiple CAZes across depth.

---

## The Framework

Three layer-wise metrics characterize concept formation:

| Metric | What it measures |
|---|---|
| **S(l) — Separation** | How distinguishable are the two concept classes at this layer? |
| **C(l) — Coherence** | Is the concept encoded as one clean direction, or smeared across many? |
| **v(l) — Velocity** | Is the concept actively forming right now, or has it already formed? |

A scored detection method identifies CAZes across the full spectrum:

| Type | Score | Description |
|---|---|---|
| **Black hole** | > 0.5 | Dominant, concentrated allocation event |
| **Moderate** | 0.05 - 0.5 | Clear allocation with moderate strength |
| **Gentle** | < 0.05 | Subtle, invisible to standard peak detection |
| **Embedding** | any (layer 0-1) | Driven by token features, not transformer computation |

---

## Seven Predictions

Verdicts from Paper 1 v2, at its 7-concept scope:

| # | Prediction | Verdict |
|---|-----------|---------|
| P1 | Mid-CAZ ablation yields optimal suppression-to-damage ratio | Not supported |
| P2 | CAZ boundaries show consistent relative ordering cross-architecture | Not supported |
| P3 | CAZ width correlates with abstraction level | Exploratory |
| P4 | Post-CAZ degradation correlates with unembedding matrix structure | Not testable as stated |
| P5 | Cross-architecture alignment is depth-matched | Deferred (the v1 "supported" verdict is withdrawn) |
| P6 | Shallow peaks encode lexical features; deep peaks encode compositional | Not supported |
| P7 | Multi-modality prevalence is architectural, not scale-dependent | Indeterminate |

None is confirmed. The [validation paper](https://doi.org/10.5281/zenodo.22016917) re-evaluates them on 17 concepts and 28 base models, where P1–P3 reach *partially supported*.

---

## Contents

| File | Description |
|---|---|
| [`CAZ_Framework.md`](CAZ_Framework.md) | Full paper — theory, metrics, predictions, related work, proof of concept |
| [`viz_caz_framework_figures.py`](viz_caz_framework_figures.py) | Script to generate all paper figures |
| [`figures/`](figures/) | Generated figures (PNG) |

---

## Reference Implementation

The CAZ extraction pipeline is implemented in [rosetta_tools](https://github.com/jamesrahenry/Rosetta_Tools) (v1.3.1 as cited by the paper), an open-source Python library providing separation, coherence, velocity, boundary detection, scored detection, Procrustes alignment, directional ablation, and feature tracking.

## Related Repositories

- [**caz_scaling**](https://github.com/jamesrahenry/caz_scaling) — 26-model empirical validation across 8 architectural families
- [**Rosetta Manifold**](https://github.com/jamesrahenry/Rosetta_Manifold) — original empirical pipeline
- [**Rosetta Program**](https://github.com/jamesrahenry/Rosetta_Program) — parent program coordinating all research

---

*James Henry · jamesrahenry@henrynet.ca · [ORCID 0009-0005-7126-9466](https://orcid.org/0009-0005-7126-9466)*
