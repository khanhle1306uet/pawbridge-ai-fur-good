# PawBridge — Exposure-Bounded Cluster Conformal Risk Control & Zero-Server Rescue Care-Pool

- **Live Digital Fundraising Web App & Fresh-Input ML Lab:** https://khanhle1306uet.github.io/pawbridge-ai-fur-good/
- **Live 1-Line `<pawbridge-widget>` Add-On Demo:** https://khanhle1306uet.github.io/pawbridge-ai-fur-good/widget-demo.html
- **Reproducible Kaggle Notebook:** https://www.kaggle.com/code/letuankhanhzz/pawbridge-ai-fur-good
- **Technical Manuscript:** [`docs/TECHNICAL_PAPER.md`](docs/TECHNICAL_PAPER.md) | **Hackathon Writeup (`<=1,500` words):** [`docs/WRITEUP.md`](docs/WRITEUP.md)

Purely digital, zero-server (`$0.00 / RM 0.00` monthly hosting & inference per `1,000` MAU) AI fundraising system built for **PetFinder.my - AI Fur Good**.

## Quick Start (Local Verification)
```bash
cd app
node scripts/test_parity.mjs   # Verify max_abs_diff == 0.0 across 19 heads & N=260 cohort allocator
node scripts/build.mjs         # Deterministic static build into app/dist/
node scripts/serve.mjs 4173    # Serve locally at http://localhost:4173
```

## Open-Source Licenses & Rule 4b Data Compliance
- **Software Source Code (`app/`, `ml/`, `notebook/`):** MIT License (`LICENSE`)
- **Documentation, Writeup & Media (`docs/`, `PLAN.md`):** CC BY 4.0 (`docs/LICENSE.md`)
- **Rule 4b Compliance:** Zero raw PetFinder.my competition CSV rows or competition photos are redistributed in this repository; all public UI pet visuals are 100% original generated WebP documentary photography & studio stills plus self-hosted WOFF2 fonts.
- **UI Craft Attribution:** UI design methodology adapted from [unslop](https://heydamir.design/unslop) by Damir Sokolovsky ([@heydamir](https://x.com/heydamir)), licensed under CC BY 4.0.
