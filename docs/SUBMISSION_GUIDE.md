# PawBridge — Zero-Cost Deployment & Kaggle Submission Guide

**Competition:** PetFinder.my — AI Fur Good ($50,000 Hackathon)  
**System:** PawBridge — Zero-Cost AI Rescue Sponsorship & Care-Pool Engine  
**Open-Source Licensing:**  
- **Code (`ml/`, `notebook/`, `app/`, `qa/`):** [MIT License](./LICENSE.md) (`app/LICENSE` & `submission/LICENSE.md`, OSI-Approved)  
- **Writeup, Documentation & Original Media (`PLAN.md`, `submission/`):** [CC BY 4.0](./LICENSE.md) (`submission/LICENSE.md`)  

---

## 1. 60-Second Zero-Cost Static Deployment (`$0.00 / month`)

PawBridge runs **100% of its machine learning inference in the browser** (`pawbridge_models.json` + HTML5 Canvas vision + SHA-256 Proof-of-Work Bot-Shield). There is **no backend server, no GPU container, no database bill for browsing/inference, and zero external API keys**.

### Step 1: Build the Production Static Bundle (Zero External Dependencies)
```bash
cd app
node scripts/build.mjs
node scripts/test_parity.mjs
```
*(Or `npm run build && npm run test:parity` — zero `node_modules` install required!)*
This produces `app/dist/`, containing:
- `index.html` + hashed static JS/CSS assets (including embedded/bundled `pawbridge_models.json` and `metrics_summary.json`)
- `pawbridge-widget.js` — standalone 1-line `<pawbridge-widget>` Web Component for PetFinder.my or any Malaysian shelter site

### Step 2A: Deploy to Cloudflare Pages (`$0.00/mo`, Unlimited Static Bandwidth, KL/SG Edge)
```bash
npx wrangler pages project create pawbridge-ai-fur-good --production-branch=main
npx wrangler pages deploy app/dist --project-name=pawbridge-ai-fur-good
```
- **Live URL format:** `https://pawbridge-ai-fur-good.pages.dev`
- **Monthly Hosting + Inference Cost per 1,000 Active Users:** **`$0.00 USD` (`RM 0.00`)**

### Step 2B: Live GitHub Pages Deployment (`$0.00/mo`)
```bash
npx gh-pages -d app/dist
```
- **Live Deployed App URL:** `https://khanhle1306uet.github.io/pawbridge-ai-fur-good/`
- **Live `<pawbridge-widget>` Sandbox URL:** `https://khanhle1306uet.github.io/pawbridge-ai-fur-good/widget-demo.html`
- **Public GitHub Repository (MIT + CC BY 4.0):** `https://github.com/khanhle1306uet/pawbridge-ai-fur-good`

### Step 2C: 1-Line Embed on Existing PetFinder.my or Shelter Pages
Any rescue portal can drop PawBridge onto an existing pet profile page without touching its backend:
```html
<script src="https://khanhle1306uet.github.io/pawbridge-ai-fur-good/pawbridge-widget.js" defer></script>
<pawbridge-widget
  pet-name="Kopi"
  species="dog"
  age-months="42"
  vaccinated="no"
  sterilized="no"
  health="minor-injury"
  state="Selangor">
</pawbridge-widget>
```

---

## 2. Pre-Submission Security & Rule Compliance Audit

Run the automated compliance check from the repository root (`d:\Kaggle Competion\petfinder_ai_fur_good`) before publishing to GitHub or submitting on Kaggle:

```bash
python -c "
import pathlib, re, sys

root = pathlib.Path('.')
skip_dirs = {'.git', 'node_modules', '.venv', 'data', '__pycache__'}
secret_pat = re.compile(r'(sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z\-_]{35}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{36}|kaggle\.json)', re.I)
live_req_pat = re.compile(r'https?://([a-z0-9\-]+\.)?petfinder\.my', re.I)

issues = []
for p in root.rglob('*'):
    if any(part in skip_dirs for part in p.parts) or not p.is_file():
        continue
    if p.suffix.lower() in {'.py', '.ipynb', '.js', '.ts', '.tsx', '.jsx', '.html', '.css', '.json', '.md', '.yml', '.yaml'}:
        txt = p.read_text(encoding='utf-8', errors='ignore')
        if secret_pat.search(txt):
            issues.append(f'SECRET_MATCH: {p}')
        if p.parts[0] in {'app', 'ml', 'notebook', 'qa'}:
            for lineno, line in enumerate(txt.splitlines(), 1):
                if 're.compile' in line:
                    continue
                if live_req_pat.search(line):
                    issues.append(f'LIVE_PETFINDER_URL: {p}:{lineno}')

# Rule 4b check: ensure no raw Kaggle competition pet photos are inside app/
for img in (root / 'app').rglob('*') if (root / 'app').exists() else []:
    if img.is_file() and img.suffix.lower() in {'.jpg', '.jpeg'} and re.match(r'^[0-9a-f]{8,}', img.stem):
        issues.append(f'RULE_4B_RAW_IMAGE: {img}')

print('AUDIT PASSED: 0 secrets, 0 live petfinder.my URLs, 0 raw competition images!' if not issues else '\n'.join(issues))
sys.exit(1 if issues else 0)
"
```

### Verified Security & Rule Guarantees
- **Zero Secrets / Zero Paid APIs:** No OpenAI, Anthropic, Gemini, Stripe Live, Firebase, or Kaggle API keys exist anywhere in the codebase or static bundle.
- **Zero `petfinder.my` Traffic:** Neither the training pipeline, notebook, web app, nor QA test suite ever scrapes, fetches, or hotlinks `petfinder.my`.
- **Rule 4b Photo Compliance:** Raw Kaggle competition datasets (`ml/data/`) are strictly local/Kaggle-attached and excluded from `app/` and public repository assets; public UI uses 100% procedural/SVG/Canvas synthetic pet illustrations plus user-selected local browser file uploads (`FileReader` in memory, never uploaded to a server).
- **Purely Digital Fundraising:** Zero physical merchandise, shipping, or inventory logistics. All simulated payment hooks (DuitNow QR, ToyyibPay, Card, Sponsor Matching Pool) are explicitly badged **Sandbox Simulation — No Real Charges**.

---

## 3. Step-by-Step Kaggle Writeup Submission Checklist

Before clicking **Submit** on the [PetFinder.my - AI Fur Good](https://www.kaggle.com/competitions/petfinder-my-ai-fur-good) Kaggle Writeup page, verify every item below:

- [ ] **1. Word Count Verification (`<= 1,500` words strict limit):**
  - Paste the contents of `submission/WRITEUP.md` into the Kaggle Writeup body (already wired with live URLs `https://khanhle1306uet.github.io/pawbridge-ai-fur-good/`, `https://khanhle1306uet.github.io/pawbridge-ai-fur-good/widget-demo.html`, `https://github.com/khanhle1306uet/pawbridge-ai-fur-good`, and `https://www.kaggle.com/code/letuankhanhzz/pawbridge-ai-fur-good`).
  - Replace `[INSERT_YOUTUBE_WALKTHROUGH_URL]` at the top of `WRITEUP.md` with your uploaded YouTube URL for `submission/demo_walkthrough.mp4`.
  - Confirm final word count remains strictly `<= 1,500` words (target `1,380–1,470` words).
- [ ] **2. Media Gallery Attachments:**
  - Upload `submission/cover_image.png` (`1600x900` editorial cover) as the **Cover Image**.
  - Upload `submission/demo_walkthrough.mp4` (`1920x1080`, `<= 180` seconds) to YouTube (set visibility to **Public** or **Unlisted** with embedding enabled) and add the YouTube URL to the **Media Gallery** (reviewers screen videos first to shortlist the Top 100!).
  - Upload all 5 product screenshots (`1440x900`) from `submission/gallery/` into the **Media Gallery** in numerical order (`01_` through `05_`).
- [ ] **3. Attach Reproducible Kaggle Notebook (`Project Files`):**
  - Under **Project Files**, attach the verified Kaggle Notebook **`letuankhanhzz/pawbridge-ai-fur-good`** (`https://www.kaggle.com/code/letuankhanhzz/pawbridge-ai-fur-good` — `notebook/pawbridge_ai_fur_good.ipynb`, confirmed `COMPLETE` with 0 errors on Kaggle Cloud).
  - Note: Attached private competition notebooks automatically transition to public visibility after the competition deadline per Kaggle Writeup rules (or set to Public upon final submission).
- [ ] **4. Public Project & Source Links:**
  - Verify the **Live Demo URL** loads in an incognito browser window in `< 2` seconds with zero login wall and allows uploading any fresh local image + editing attributes in the **Fresh-Input ML Lab**.
  - Verify the **GitHub Repository** is **Public** and includes `app/LICENSE` and `submission/LICENSE.md` (MIT + CC BY 4.0 dual open-source notice), `PLAN.md`, `ml/`, `notebook/`, `app/`, and `submission/`.
- [ ] **5. Track & Category Award Eligibility Check:**
  - Confirm Main Track + all three `$5,000` Category Awards (**Budget Deployment**, **Community Engagement**, **Premium Feature**) are selected/applicable in the submission form.
