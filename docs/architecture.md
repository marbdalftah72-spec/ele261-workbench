# Architecture

How the ELE 261 defect-detection workbench fits together. Diagrams are
Mermaid source, rendered natively by GitHub in Markdown files, so the
diagram and the code it describes can change in the same commit.

## System context (C4 level 1)

```mermaid
flowchart TB
    accTitle: ELE 261 workbench system context
    accDescr: Team members prepare a fixed dataset split and evaluation protocol; model builders train on defect-free images; the shared evaluation script produces comparable results shown in the workbench demo.
    team["Team members<br/>[Person]<br/>Prepare data and protocol"]
    builders["Model builders<br/>[Person]<br/>Train anomaly models"]
    system["Defect Detection Workbench<br/>[Software System]<br/>Dataset, preprocessing, evaluation, demo"]
    drive["Google Drive<br/>[External System]<br/>Dataset and document downloads"]
    pages["GitHub Pages<br/>[External System]<br/>Hosts the interactive demo"]
    team -->|"publishes fixed split and protocol"| system
    builders -->|"submit predictions and anomaly maps"| system
    system -->|"links prepared packages"| drive
    system -->|"deploys index.html demo"| pages
```

## Container view (C4 level 2)

```mermaid
flowchart TB
    accTitle: ELE 261 workbench containers
    accDescr: A fixed dataset manifest feeds preprocessing and a data loader; convolutional autoencoder and PatchCore models train on defect-free images; one shared evaluation script scores both; results are presented in the workbench page.
    subgraph repo["ele261-workbench repository"]
        manifest["Dataset package<br/>[Container: member2/]<br/>Fixed manifest and split"]
        prep["Preprocessing<br/>[Container: Python / OpenCV]<br/>Baseline vs CLAHE + Gaussian"]
        loader["Data loader<br/>[Container: Python]<br/>Augmentation on Train split only"]
        ae["Convolutional Autoencoder<br/>[Container: Model]<br/>Reconstruction anomaly score"]
        patchcore["PatchCore<br/>[Container: Model]<br/>Feature-memory anomaly score"]
        evaluate["Shared evaluation<br/>[Container: evaluation.py]<br/>One protocol for every model"]
        demo["Workbench demo<br/>[Container: index.html]<br/>Interactive results on real data"]
    end
    manifest -->|"fixed Train / Validation / Final Test split"| prep
    prep -->|"preprocessed images"| loader
    loader -->|"defect-free Train images"| ae
    loader -->|"defect-free Train images"| patchcore
    ae -->|"image scores and anomaly maps"| evaluate
    patchcore -->|"image scores and anomaly maps"| evaluate
    evaluate -->|"unified results format"| demo
```

## Evaluation flow

```mermaid
sequenceDiagram
    accTitle: Unified evaluation sequence
    accDescr: Threshold is tuned on Validation only; the Final Test split is opened once for the reported result.
    autonumber
    actor Builder as Model builder
    participant Loader as Data loader
    participant Model as Anomaly model
    participant Eval as evaluation.py
    Builder->>Loader: request Train split (defect-free only)
    Loader-->>Builder: training images, augmentation applied
    Builder->>Model: train
    Builder->>Eval: Validation scores
    Eval-->>Builder: threshold at maximum image-level F1
    Builder->>Eval: Final Test scores (opened once)
    Eval-->>Builder: reported metrics, no further tuning
```

## Rules the diagrams encode

| Rule | Where it is enforced |
|---|---|
| Train on defect-free images only | Dataset package and data loader |
| Augmentation on the Train split only | `member2/data_loader.py` |
| Threshold tuned on Validation only (max image-level F1) | Unified evaluation protocol |
| Final Test opened once, no tuning on it | Unified evaluation protocol |
| Every model judged by the same script | `evaluation.py` |

## Diagram conventions

- One abstraction level per diagram (context, then containers, then flow).
- Every element carries a name, a type in brackets, and a one-line responsibility.
- Arrows are unidirectional and labelled with a verb phrase.
- Keep each diagram under 20 elements; split instead of shrinking.
- Update the diagram in the same commit as the architecture change.
