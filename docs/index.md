# ELE 261 Workbench — Documentation

Automated industrial defect detection workbench: image processing, dataset
protocol, preprocessing, and unified evaluation for casting defect inspection.

> Verified results on this project's casting test split (7,348 images):
> Custom CNN **76.36%** accuracy; MobileNetV2 **715/715** correct on that
> test split. These figures describe that split only — not a general
> production guarantee.

## How this documentation is organised

This site follows the [Diataxis](https://diataxis.fr/) structure, so each
page serves one reader need. Nothing here replaces the existing documents;
this page is the map to them.

### Tutorials — learn by doing
- Start with the [project README](../README.md) for setup and the shortest
  path to running the workbench.
- Then read the [project specification](../project_specification.md) end to
  end once, in order.

### How-to guides — solve a specific problem
- Choose or justify a dataset: [dataset decision](../dataset_decision.md)
- Evaluate a model the same way every time:
  [unified evaluation protocol](../unified_evaluation_protocol.md)

### Reference — look up exact facts
- Metric definitions and formulas:
  [evaluation metrics guide](evaluation_metrics_guide.md)
- Evaluation implementation: [`evaluation.py`](../evaluation.py)

### Explanation — understand why
- Why a single unified protocol matters: comparability across models
  (Custom CNN vs. transfer-learning baselines such as MobileNetV2) only
  holds when splits, preprocessing, and metrics are fixed. The reasoning
  is recorded in the
  [unified evaluation protocol](../unified_evaluation_protocol.md) and the
  [dataset decision](../dataset_decision.md).

## Reading paths

| Reader | Path |
| --- | --- |
| First visit | README -> project specification -> evaluation metrics guide |
| Reproducing results | dataset decision -> unified evaluation protocol -> `evaluation.py` |
| Reviewing claims | unified evaluation protocol -> evaluation metrics guide |

## Maintaining these docs

- One topic per file; lowercase, hyphenated filenames.
- One `#` heading per page; headings in strict order.
- Internal links are relative paths so they work on GitHub and in a
  generated site (MkDocs Material / VitePress) without rewriting.
- New pages are added to the section above that matches their Diataxis
  type — never as a flat, ungrouped list.
