# Automated Defect Detection in Industrial Products

**ELE 261 — Image Processing** · Lecturer: **Dr. Ahmed Magdy**
Member 1 + Member 2 work package — research, dataset, preprocessing, and the unified evaluation protocol.

**Live demo (Defect Detection Workbench):** https://marbdalftah72-spec.github.io/ele261-workbench/

---

## Start here — Members 3 & 4

1. **Download the prepared dataset** (metal_nut, fully split and documented — ready for training):
   https://drive.google.com/file/d/1I1g4LMojH_vV7JWAH5hOhZQXibXcZad4/view
2. **Read the unified evaluation protocol** — the rules both models are judged by:
   https://drive.google.com/file/d/1qlfegbKDG9ZucJjWLcHKZXNiDYcab9Yt/view
3. **Use the shared evaluation script** for all reported numbers:
   https://drive.google.com/file/d/1VzeeulLyD3wMC2ZFr_zHuACJv_xWCDnO/view
4. Train on **defect-free images only**. Tune the threshold on the **Validation** split only (max image-level F1). The **Final Test** split is opened once, on evaluation day — no tuning on it.

## Repository contents

| Path | What it is |
|---|---|
| `index.html` | The Defect Detection Workbench — interactive demo on real data |
| `proposal_v3.pdf` | Full research proposal (the brief's 8 sections) |
| `project_specification.md` | Fixed project specification: data, models, image size, settings |
| `dataset_decision.md` | Dataset selection decision and its justification |
| `unified_evaluation_protocol.md` | The unified evaluation protocol |
| `evaluation.py` | The shared evaluation script |
| `member2/` | Dataset package: fixed manifest, dataset description, exploration, old-vs-new comparison |
| `member2/preprocessing.py` | Baseline vs Enhanced preprocessing (CLAHE + Gaussian) |
| `member2/data_loader.py` | Data loader enforcing the fixed split (augmentation: Train only) |
| `member2/samples/` | Visual grids: Original · Baseline · Enhanced · Ground Truth |

## Downloads (Google Drive)

- **Proposal:** https://drive.google.com/file/d/1Ya3hq3r5SUxPGdYFGuw4shj3-h8tKWE6/view
- **Explainer video:** https://drive.google.com/file/d/17P721Gkj6KM9WTbKz0lNPx7IEcAvCbFn/view
- **Member 2 package (zip):** https://drive.google.com/file/d/1t69ifZp4FrwHSQtdbS6UdfNWbuG5wSKK/view
- **Prepared dataset (zip):** https://drive.google.com/file/d/1I1g4LMojH_vV7JWAH5hOhZQXibXcZad4/view
- **Project specification:** https://drive.google.com/file/d/16F3iHg832fDFOirPfQJgd51-_uiFPWUJ/view
- **Dataset decision:** https://drive.google.com/file/d/1OSxrVOynGLRAQBoFbP8VbFdAXL2K7eAL/view

## Deliverables — Members 3 & 4

Member 3: **Convolutional Autoencoder** · Member 4: **PatchCore**.
Each submits **7 outputs** in the unified 9-field results format: predictions file, image-level anomaly scores, pixel-level anomaly maps, the matching ground truth, initial evaluation results, visual examples, and run files with documentation.
**Deadline: December 5.** Final unified evaluation: **December 6**.


---

## 📸 Project Snapshot

<p align="center">
  <a href="https://marbdalftah72-spec.github.io/ele261-workbench/">
    <img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f172a,50:1e3a8a,100:2563eb&height=180&section=header&text=ELE261%20Workbench&fontSize=38&fontColor=ffffff&fontAlignY=38&desc=Image%20Processing%20%7C%20Defect%20Detection%20%7C%20OpenCV&descAlignY=58&descSize=16" alt="ELE261 Workbench project cover" />
  </a>
</p>

<p align="center">
  <a href="https://github.com/marbdalftah72-spec/ele261-workbench">
    <img src="https://github-readme-stats.vercel.app/api/pin/?username=marbdalftah72-spec&repo=ele261-workbench&theme=tokyonight&hide_border=true" alt="ELE261 Workbench repository card" />
  </a>
</p>

<p align="center">
  <a href="https://marbdalftah72-spec.github.io/portfolio/">🌐 Portfolio</a> ·
  <a href="https://github.com/marbdalftah72-spec">🐙 GitHub Profile</a>
</p>

## More projects

- [arabic-ai-support-platform](https://github.com/marbdalftah72-spec/arabic-ai-support-platform) — Arabic customer-support platform in Python: TF-IDF retrieval, cited answers and human escalation.
- [inventory-optimization-rl](https://github.com/marbdalftah72-spec/inventory-optimization-rl) — warehouse inventory optimization with tabular Q-learning, DQN and PPO, benchmarked against base-stock policies.
- [portfolio](https://github.com/marbdalftah72-spec/portfolio) — portfolio site repository; live site: [marbdalftah72-spec.github.io/portfolio](https://marbdalftah72-spec.github.io/portfolio/).
