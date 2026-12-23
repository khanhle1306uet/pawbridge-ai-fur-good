# PawBridge Malaysia — Web App & Standalone `<pawbridge-widget>`

Zero-backend-cost static web application (`app/dist/`) and 1-line drop-in Web Component (`app/dist/pawbridge-widget.js`) built for the **PetFinder.my - AI Fur Good** Hackathon.

## Key Engineering Highlights
- **$0.00 / 1,000 Active Users**: 100% client-side JavaScript ML inference (`<5ms`) + HTML5 `<canvas>` pixel-level computer vision (`<8ms`), deployable to Cloudflare Pages or GitHub Pages free tier with zero paid API keys.
- **5 Integrated Rescue Flows**:
  1. **Care-Pool & 5-Guardian Circles Hub** — Solves cute-puppy cannibalization via `Exposure-Bounded Cluster-LTT` (`q=0.45, δ=0.05`, RM 220 cluster cap, `0/5` fold violations) + `3-Stratum CS-DCC` 90% Conformal Bounds + Daily 30s Rescue Spotter Matching Challenge.
  2. **Live Fresh-Input ML Lab** — Upload any fresh pet photo from disk + edit any PetFinder tabular/text attribute to inspect live `CV-CBC` stay-risk curves, `3-Stratum CS-DCC` 90% conformal bounds, `Cluster-LTT` certification (`λ=0.56`), Canvas `192×192` optical diagnostics, non-circular deficit coverage + within-rescuer (`RescuerID` FE / Cinelli-Hazlett `RV_q`) sensitivity, and Hybrid One-Class + HGB anomaly screening (`max_abs_diff == 0.0` vs Python).
  3. **Twin-Pet Care Pass & AI Photo Coach** — Printable high-DPI Pet Wellness & ID Passport + automatic Shelter Twin matching for RM 9.90 / RM 15.00 monthly recurring support.
  4. **1-Line `<pawbridge-widget>` Sandbox** — Open Shadow DOM custom element (`dist/pawbridge-widget.js`) with bilingual EN / Bahasa Malaysia support.
  5. **Unit Economics, SHA-256 Request Guard & Latency Benchmark** — Pocket-calculator-exact dual-currency (`RM` + `USD`) sustainability calculator (`$0.00` vs `$6.35` Flash VLM vs `$79.00` Frontier 3-Agent Chain per 1k MAU) + live WebCrypto SHA-256 Proof-of-Work & velocity guard verifier + measured Desktop & `4x` CPU-throttled Mobile per-listing & `N=260` cohort lazy-heap benchmark (`dist/benchmark_latency.json`).
- **Competition Rule 4b Compliance**: Zero external requests or scraping targeting `petfinder.my`; zero raw competition photographs redistributed in public assets (100% procedural Canvas/SVG studio illustrations + local user uploads).
- **License**: MIT License (`LICENSE`), creative copy/figures CC BY 4.0.

## Build & Verify Commands
```bash
npm run build        # Builds app/dist/ and standalone app/dist/pawbridge-widget.js in <150ms
npm run test:parity  # Runs Node inference latency, monotonicity, PoW & parity assertions
npm run serve        # Serves app/dist/ locally on http://127.0.0.1:4173
```
