#!/usr/bin/env python3
"""
Strict Lean 4 Axiom Allowlist & `leanchecker` Verification Script.

Usage:
    python scripts/check_lean_axioms.py --project-dir formal/lean4 --lib NextGenRLInvariants --modules NextGenRLInvariants
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from arxiv_to_code.formal_papers_verifier import _audit_spec_axioms_with_lean  # noqa: E402
from arxiv_to_code.lean_provisioner import build_lean_process_env, get_lean_versions  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Lean 4 modules against exact standard axiom allowlist + leanchecker.")
    parser.add_argument("--project-dir", type=str, default="formal/lean4")
    parser.add_argument("--lib", type=str, default="NextGenRLInvariants")
    parser.add_argument("--modules", type=str, default="ArxivToCode,NextGenRLInvariants")
    args = parser.parse_args()

    info = get_lean_versions()
    if not info["installed"]:
        print(json.dumps({"error": "Lean toolchain not installed"}), file=sys.stderr)
        return 2
    env = build_lean_process_env()
    mods = [m.strip() for m in args.modules.split(",") if m.strip()]
    res = _audit_spec_axioms_with_lean(
        spec_root=Path(args.project_dir).resolve(),
        lib_name=args.lib,
        lean_bin=info["binaries"]["lean"] or "lean",
        lake_bin=info["binaries"]["lake"] or "lake",
        env=env,
        target_modules=mods,
    )
    print(json.dumps(res, indent=2))
    return 0 if res.get("passed") else 1


if __name__ == "__main__":
    sys.exit(main())
