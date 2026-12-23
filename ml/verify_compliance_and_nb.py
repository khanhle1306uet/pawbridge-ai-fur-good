"""Verify zero prohibited URLs/secrets in ml/ & notebook/, and compile-check every notebook cell."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    bad_domain = re.compile(r"petfinder" + r"\.my", re.IGNORECASE)
    bad_secret = re.compile(r"(KGAT_[A-Za-z0-9]{16,}|sk-[A-Za-z0-9]{20,})")
    violations = []

    for folder in ("ml", "notebook"):
        for p in (ROOT / folder).rglob("*"):
            if p.is_dir() or ".venv" in p.parts or "data" in p.parts:
                continue
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".pyc"}:
                continue
            if p.name == "verify_compliance_and_nb.py":
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if bad_domain.search(txt):
                violations.append(f"DOMAIN_HIT: {p}")
            if bad_secret.search(txt):
                violations.append(f"SECRET_HIT: {p}")

    assert not violations, f"Compliance violations found: {violations}"

    for nb_rel in ("notebook/pawbridge_ai_fur_good.ipynb", "notebook/kaggle_kernel/pawbridge_ai_fur_good.ipynb"):
        nb_path = ROOT / nb_rel
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        for i, cell in enumerate(code_cells):
            src = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
            compile(src, f"{nb_rel}#cell_{i}", "exec")
            assert cell.get("outputs"), f"{nb_rel}#cell_{i} has empty outputs!"
            assert cell.get("execution_count") == i + 1, f"{nb_rel}#cell_{i} missing execution_count!"

    print(f"COMPLIANCE & NOTEBOOK EXECUTION PASSED: 0 domain hits, 0 secrets, {len(code_cells)}/{len(code_cells)} executed cells verified.")


if __name__ == "__main__":
    main()
