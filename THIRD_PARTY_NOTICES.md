# Third-Party Notices and Attribution

This file credits third-party data, methods, and libraries referenced or
used by this repository. It does not grant any license to the original
code or documentation in this repository, and it does not replace the
license terms of any third-party component listed below. Each component
remains under its own terms.

## Dataset: MVTec AD (metal_nut category)

- Source: MVTec AD — A Comprehensive Real-World Dataset for
  Unsupervised Anomaly Detection, by MVTec Software GmbH.
- Dataset page: https://www.mvtec.com/company/research/datasets/mvtec-ad
- License: Creative Commons Attribution-NonCommercial-ShareAlike 4.0
  International (CC BY-NC-SA 4.0):
  https://creativecommons.org/licenses/by-nc-sa/4.0/
- Copyright: 2019 MVTec Software GmbH.

The dataset is not covered by any license that may apply to code in this
repository. In particular, the CC BY-NC-SA 4.0 terms require attribution,
prohibit commercial use of the data, and require adaptations of the data
to be shared under the same license terms.

Changes made for this project (see `dataset_decision.md`): only the
`metal_nut` category is used; images are resized to 256x256 for the
project protocol; the test images are split into Validation and Final
Test subsets with a fixed seed; and Baseline/Enhanced preprocessing
variants (including CLAHE and Gaussian filtering) are prepared for
comparison. Any redistributed prepared split derived from MVTec AD
remains subject to CC BY-NC-SA 4.0.

Please cite the dataset paper in scientific work:

```bibtex
@inproceedings{Bergmann2019MVTecAD,
  title     = {MVTec AD -- A Comprehensive Real-World Dataset for
               Unsupervised Anomaly Detection},
  author    = {Bergmann, Paul and Fauser, Michael and
               Sattlegger, David and Steger, Carsten},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer
               Vision and Pattern Recognition (CVPR)},
  pages     = {9584--9592},
  year      = {2019},
  doi       = {10.1109/CVPR.2019.00982}
}
```

## Methods and libraries

- PatchCore is a published anomaly-detection method referenced by this
  project; published benchmark figures quoted in project documents are
  literature results, not results of this repository. Where the Anomalib
  library is used, it is licensed separately under the Apache License
  2.0; see https://github.com/open-edge-platform/anomalib and retain its
  license and any NOTICE attributions when redistributing it.
- PyTorch, OpenCV, and any other libraries used by code in this
  repository are licensed separately by their respective copyright
  holders. Installing or calling a library does not transfer its license
  to this project's original code, and no upstream library source is
  claimed as original work here.

## Original work

Original code, evaluation protocol, and documentation in this repository
were prepared for the ELE 261 Image Processing project. No license to
that original work is granted by this notices file; see a `LICENSE`
file in this repository if one is added by the project owners.
