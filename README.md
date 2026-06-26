# Adapting Patch-ioner for Medical Image Captioning: A Study on OSSN Eye Disease

> **Author:** Disha Lakhanpal | **Mentor:** Shagun Mam | **Supervisor:** Dr. Dinesh Singh

---

## Overview

This repository presents a systematic study on adapting **Patch-ioner** for **Ocular Surface Squamous Neoplasia (OSSN)** eye disease image captioning. We investigate whether zone-aware feature extraction, domain-specific decoders (BioGPT), and memory bank projection improve medical image captioning over a simple fine-tuned baseline.

**Research Questions:**

> **RQ1:** Do zone-aware features improve over global average patch features for OSSN captioning?

> **RQ2:** Does Talk2DINO + Memory Bank projection improve over simple Linear projection for small medical datasets?

---

## Background: Patch-ioner

[Patch-ioner](https://github.com/aimagelab/Patch-ioner) (*One Patch to Caption Them All*) is a unified zero-shot captioning framework that uses DINOv2 as a vision backbone, Talk2DINO + memory bank (500K COCO captions) for vision-language bridging, and GPT-2 as a text decoder. We adapt and extend this framework for the OSSN medical domain.

---

## Our Contributions

1. **Simplified Fine-tuning Pipeline** — Removing Talk2DINO + memory bank and replacing with a simple Linear projection + OSSN fine-tuning gives strong results on medical images

2. **Zone-Aware Feature Extraction** — Novel attention-based zone detection (Core / Boundary / Margin) using DINOv2 attention maps with Gaussian smoothing, enabling region-specific captioning without manual segmentation labels

3. **BioGPT Decoder** — First evaluation of BioGPT (pretrained on 15M PubMed abstracts) as a medical domain decoder for eye disease captioning

4. **Memory Bank Failure Analysis** — Empirical finding that Talk2DINO + Memory Bank projection degenerates on small medical datasets — an important negative result

---

## Pipeline Architectures

### Pipeline A: Simple Linear Projection
```
Image → DINOv2 → avg all patches → Linear(768→768) → GPT-2 / BioGPT → Caption
```

### Pipeline B: Zone-Aware Linear Projection
```
Image → DINOv2 → Attention Map → Gaussian Smoothing (sigma=2.0)
                                          |
              Core patches (top 25%)      → Linear(768→768) --|
              Boundary patches (25-60%)   → Linear(768→768) --|--> weighted sum → GPT-2 / BioGPT
              Margin patches (bottom 40%) → Linear(768→768) --|
                                 learnable zone weights
```

### Pipeline C: Talk2DINO + OSSN Memory Bank
```
Image → DINOv2 → avg patches → Talk2DINO → OSSN MemBank (762) → GPT-2 / BioGPT → Caption
```

---

## Dataset

| Property | Details |
|----------|---------|
| Disease | Ocular Surface Squamous Neoplasia (OSSN) |
| Total images | 159 anterior segment eye images |
| Train split | 127 images |
| Test split | 32 images (strict hold-out, never seen during training) |
| Annotations | Expert ophthalmologist captions |
| Augmentation | Rule-based paraphrasing → 762 training captions (6x expansion) |

---

## Results

### Ablation Study — All models fine-tuned and evaluated on OSSN (32 unseen test images)

| Model | Projection | Decoder | BLEU-1 | BLEU-4 | METEOR | ROUGE-L | CIDEr | CLIP-S |
|-------|-----------|---------|:------:|:------:|:------:|:-------:|:-----:|:------:|
| GPT-2 + Linear | Linear | GPT-2 | 0.527 | **0.214** | 0.267 | 0.438 | **0.639** | 0.803 |
| BioGPT + Linear | Linear | BioGPT | 0.517 | 0.180 | 0.257 | 0.414 | 0.509 | 0.805 |
| **Zone-GPT2 + Linear** | Linear+Zones | GPT-2 | **0.540** | 0.182 | **0.276** | **0.442** | 0.539 | **0.806** |
| Zone-BioGPT + Linear | Linear+Zones | BioGPT | 0.471 | 0.098 | 0.231 | 0.354 | 0.283 | 0.792 |
| GPT-2 + T2D+MB | T2D+OSSN MB | GPT-2 | degenerate* | | | | | |
| BioGPT + T2D+MB | T2D+OSSN MB | BioGPT | degenerate* | | | | | |
| Zone-GPT2 + T2D+MB | T2D+OSSN MB | GPT-2 | degenerate* | | | | | |
| Zone-BioGPT + T2D+MB | T2D+OSSN MB | BioGPT | degenerate* | | | | | |

**Bold** = best score per metric. **Best overall model: Zone-GPT2 + Linear.**

> *degenerate: All Talk2DINO + Memory Bank models produced identical captions for every
> test image due to degenerate retrieval from a small homogeneous memory bank. See Finding 3.

---

### COCO Karpathy Test — Zero-Shot Verification (5000 general images, original Patch-ioner pipeline)

Note: These results verify our reproduction of the original pipeline on general images.
They are NOT comparable with the OSSN ablation above (different domain, different task).

| Metric | Patch-ioner Paper | Our Reproduction |
|--------|:-----------------:|:----------------:|
| CIDEr | 69.2 | 59.06 |
| RefPAC-S | 87.4 | **88.36** |
| BLEU@4 | 23.6 | 19.24 |
| CLIP-S | 72.8 | 72.74 |

---

## Key Findings

### Finding 1 — Zone-Aware Features Improve Semantic Alignment
Zone-GPT2 achieves the best BLEU-1 (0.540), METEOR (0.276), ROUGE-L (0.442) and
CLIP-S (0.806) across all models. Learned zone weights are nearly equal
(Core: 0.332, Boundary: 0.331, Margin: 0.337), suggesting all three anatomical
zones contribute equally to OSSN caption generation — consistent with clinical
practice where ophthalmologists describe the entire lesion context.

### Finding 2 — BioGPT vs GPT-2: Metrics vs Clinical Quality
BioGPT generates clinically precise terminology (neovascularization, blood vessel
proliferation) reflected by higher CLIP-S (0.805 vs 0.803). Lexical overlap metrics
(BLEU, CIDEr) favor GPT-2 because ground truth annotations use simpler clinical
language. This highlights a fundamental limitation of word-overlap metrics for
medical image captioning — CLIP-S is a more reliable indicator of quality.

### Finding 3 — Talk2DINO + Memory Bank Degenerates on Small Datasets
When the OSSN memory bank (762 captions) replaces the COCO memory bank (500K),
retrieval degenerates — all test images retrieve the same entry, producing identical
captions. This occurs because OSSN images are visually homogeneous and Talk2DINO
maps them all to nearly the same point in CLIP text space.

Key insight: Memory bank projection requires minimum dataset diversity. Below this
threshold, simple linear projection with fine-tuning is strictly superior.

---

## Learned Zone Weights

| Zone | Description | Weight |
|------|-------------|--------|
| Core | Lesion center (top 25% attention) | 0.332 |
| Boundary | Lesion edge (25-60% attention) | 0.331 |
| Margin | Surrounding tissue (bottom 40%) | 0.337 |

---

## Repository Structure

```
ossn-medical-captioning-ablation/
├── scripts/
│   ├── extract_dino_features.py
│   ├── extract_zone_features.py
│   ├── finetune_gpt2.py
│   ├── finetune_biogpt.py
│   ├── finetune_zone_gpt2.py
│   ├── finetune_zone_biogpt.py
│   ├── inference_gpt2.py
│   ├── inference_biogpt.py
│   ├── inference_zone_gpt2.py
│   └── inference_zone_biogpt.py
├── configs/
│   └── patchioner_ossn.yaml
├── results/
│   ├── gpt2_evaluation.json
│   ├── biogpt_evaluation.json
│   ├── zone_gpt2_evaluation.json
│   ├── zone_biogpt_evaluation.json
│   └── full_ablation_report.txt
└── requirements.txt
```

---

## Installation

```bash
git clone https://github.com/Drishtu22/ossn-medical-captioning-ablation
cd ossn-medical-captioning-ablation
pip install -r requirements.txt
```

---

## Limitations

- Small dataset (127 training images) — high variance on 32-image test set
- No clinical validation by ophthalmologists
- Zone detection is unsupervised — may not align with clinical definitions in all cases
- Talk2DINO + Memory Bank requires minimum dataset size to avoid degenerate retrieval

---

## Future Work

- Larger OSSN dataset (500+ images) for effective memory bank retrieval
- Supervised zone detection using lesion segmentation masks
- Clinical evaluation by ophthalmologists
- Cross-disease generalization (pterygium, conjunctivitis, corneal ulcer)
- Structured report generation with separate sentences per anatomical zone

---

## Citation

```bibtex
@article{bianchi2025patch,
  title={One Patch to Caption Them All: A Unified Zero-Shot Captioning Framework},
  author={Bianchi, Lorenzo and Pacini, Giacomo and Carrara, Fabio and Messina, Nicola
          and Amato, Giuseppe and Falchi, Fabrizio},
  year={2025}
}
```

---

## Acknowledgements

- [Patch-ioner](https://github.com/aimagelab/Patch-ioner) — base framework
- [DINOv2](https://github.com/facebookresearch/dinov2) — vision backbone
- [BioGPT](https://github.com/microsoft/BioGPT) — biomedical language model
- [OpenAI CLIP](https://github.com/openai/CLIP) — vision-language evaluation
