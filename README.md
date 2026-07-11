# FoReCo: Foundation-Guided Proposal Distribution and Context-Consistent Representation Learning for Few-Shot Object Detection

> **Paper status:** The FoReCo paper is currently under review.

FoReCo is a few-shot object detection framework built upon [DE-ViT](https://github.com/mlzxy/devit). It uses frozen visual foundation-model representations and class prototypes to improve the localization and recognition of novel categories from only a few annotated examples.

FoReCo contains two main components:

- **Foundation-Space Class-Wise Proposal Generator (FCPG):** generates category-aware object proposals directly from foundation-model features and class prototypes, reducing dependence on a separately pretrained proposal generator.
- **Cross-Scale Contextual Consistency Mechanism (CSCM):** constructs support regions with different contextual scales and uses their prediction consistency to obtain more reliable region representations and classification results.

The implementation, environment configuration, dataset organization, prototype construction, training scripts, and evaluation settings generally follow DE-ViT.

## Installation

```bash
git clone <FoReCo-repository-url>
cd FoReCo

conda create -n foreco python=3.9
conda activate foreco

pip install -r requirements.txt
pip install -e .
```

FoReCo is developed using Detectron2 and follows the dependency configuration of DE-ViT. Please refer to the original [DE-ViT repository](https://github.com/mlzxy/devit) if additional environment or compilation issues occur.

## Enable FoReCo

Before training or evaluating FoReCo, open:

```text
FoReCo/detectron2/modeling/meta_arch/foreco/__init__.py
```

Set both switches to `True`:

```python
USE_CSCM = True
USE_FCPG = True
```

Both modules should be enabled when running the complete FoReCo framework.

## Dataset Preparation

The dataset preparation and directory organization follow DE-ViT. Please prepare the datasets, class splits, support examples, category prototypes, and pretrained checkpoints according to the instructions provided in DE-ViT.

FoReCo is evaluated under the following settings:

- **COCO few-shot object detection:** 10-shot and 30-shot settings;
- **PASCAL VOC few-shot object detection:** 1-, 2-, 3-, 5-, and 10-shot settings on three standard splits;
- **COCO one-shot object detection:** standard one-shot splits.

Please check [Downloads.md](Downloads.md) and [Tools.md](Tools.md), when available in the repository, for dataset links, checkpoint preparation, prototype construction, and weight conversion. The corresponding files and annotations should remain consistent with the DE-ViT configuration.

## Training

Download and prepare the required datasets, DINOv2 weights, category prototypes, and initialization checkpoints before training.

The training commands follow the DE-ViT script interface.

```bash
# COCO few-shot object detection
vit=l task=fsod dataset=coco shot=10 bash scripts/train.sh
vit=l task=fsod dataset=coco shot=30 bash scripts/train.sh

# PASCAL VOC few-shot object detection
vit=l task=fsod dataset=voc split=1 shot=5 bash scripts/train.sh

# COCO one-shot object detection
vit=l task=osod dataset=coco split=1 bash scripts/train.sh
```

Available script-level options generally follow DE-ViT:

```text
task:     fsod / osod
dataset:  coco / voc
vit:      s / b / l
shot:     1 / 2 / 3 / 5 / 10 / 30, depending on the benchmark
split:    1 / 2 / 3 for PASCAL VOC and 1 / 2 / 3 / 4 for COCO one-shot
num_gpus: number of GPUs used for training
```

Detectron2 configuration options can also be appended to the command line. For example:

```bash
vit=l task=fsod dataset=coco shot=10 num_gpus=4 \
    bash scripts/train.sh \
    OUTPUT_DIR output/foreco/coco/10shot
```

## Evaluation

Evaluation uses the same environment variables and dataset settings as training.

```bash
# COCO 10-shot evaluation
vit=l task=fsod dataset=coco shot=10 bash scripts/eval.sh

# COCO 30-shot evaluation
vit=l task=fsod dataset=coco shot=30 bash scripts/eval.sh

# PASCAL VOC split-3, 5-shot evaluation
vit=l task=fsod dataset=voc split=3 shot=5 bash scripts/eval.sh

# COCO one-shot split-1 evaluation
vit=l task=osod dataset=coco split=1 bash scripts/eval.sh
```

All required datasets, prototypes, and checkpoints must be prepared before evaluation.

## Notes

- FoReCo uses the DE-ViT training and evaluation pipeline as its implementation basis.
- Keep the dataset registration, category splits, support examples, and prototype files consistent with DE-ViT.
- Enable both `USE_FCPG` and `USE_CSCM` to run the complete FoReCo model.
- When FCPG is enabled, class-wise proposals are generated from foundation-space representations and class prototypes rather than relying on a separately pretrained RPN.
- The paper and code are still being organized during the review process. Checkpoints and additional instructions will be updated when they are ready for release.

## Acknowledgement

This repository is built upon [DE-ViT](https://github.com/mlzxy/devit) and [Detectron2](https://github.com/facebookresearch/detectron2), and uses visual representations from [DINOv2](https://github.com/facebookresearch/dinov2).

We sincerely thank the authors and contributors of DE-ViT, Detectron2, DINOv2, [RegionCLIP](https://github.com/microsoft/RegionCLIP), and the broader open-source computer vision community for their valuable work.

## Citation

The FoReCo paper is currently under review. Citation information will be provided after the paper becomes publicly available.

Please also consider citing DE-ViT and the related foundation-model works on which this repository is built.

## License

Please follow the licenses of this repository and all third-party projects, pretrained models, and datasets used by FoReCo.
