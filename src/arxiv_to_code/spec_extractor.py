"""
Full-Paper Ingestion, Author-Repo Discovery & `PaperSpecification` Extractor (`spec_extractor.py`).

Implements Phase 1 of the paper-specific synthesis pipeline:
  1. Full-paper fetching & caching: prefers arXiv `/e-print/<id>` (LaTeX source for exact
     equations, `\\begin{algorithm}`, and appendices) and falls back to `/pdf/<id>`,
     cached under `~/.cache/arxiv_to_code/papers/` (overridable via
     `ARXIV_TO_CODE_PAPER_CACHE_DIR`). Supports an explicit offline fixture directory.
  2. Section parser: parses LaTeX (`\\section`, `\\subsection`, `\\begin{algorithm}`,
     `\\appendix`, equations) or extracted PDF/Markdown text into indexed sections with
     character spans (no silent `[:4000]` truncation).
  3. Author-repo discovery: scans full paper text & LaTeX source for GitHub/GitLab/Codeberg
     URLs and optionally queries GitHub API for license/language metadata when online.
  4. Structured `PaperSpecification` extraction:
     - Loads curated/offline golden spec fixtures when present.
     - Otherwise performs deterministic section-grounded structural extraction (without
       calling an LLM), attaching a `SectionCitation` to each extracted `AlgorithmStep`
       (and validating all non-null `AlgorithmStep`, `Assumption`, `IOSpec`, and
       `ParameterSpec` citations via `validate_spec_citations`). Emits explicit
       `MISS-SPEC-DETAILS` when no executable pseudocode or equation is extracted for an
       unknown paper.
     - Records `MissingRequirement` entries when critical details are absent (e.g., model
       weights, attention-map hooks, abstract-only input) and sets `implementability` to
       `"partial"` or `"unsupported"` rather than fabricating details.
     - Enforces `provenance_label = "proposed_mitigation"` whenever `paper_role == "attack_only"`.
  5. Traceability generation: emits `traceability.md` mapping `step_id` / `requirement_id`
     -> paper section -> generated Python symbol and line number (or `MISSING`).
"""

from __future__ import annotations

import ast
import gzip
import io
import json
import os
import re
import tarfile
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .langextract_engine import (
    BLOCKED_REPO_URLS,
    VERIFIED_REPO_ALLOWLIST,
    extract_text_from_document_path,
    fetch_paper_by_id,
    normalize_arxiv_id,
    safe_slug,
)
from .models import (
    AlgorithmStep,
    AuthorRepoInfo,
    IOSpec,
    MissingRequirement,
    PaperSpecification,
    SectionCitation,
)

DEFAULT_FIXTURE_SPEC_DIR: Path = Path(__file__).resolve().parents[2] / "eval_suites" / "specs"
_TRUTHY = frozenset({"1", "true", "yes", "on"})


def _is_offline() -> bool:
    return os.environ.get("ARXIV_TO_CODE_OFFLINE", "").strip().lower() in _TRUTHY


def get_paper_cache_dir(override: Optional[Path | str] = None) -> Path:
    if override is not None:
        return Path(override).expanduser().resolve()
    env_dir = os.environ.get("ARXIV_TO_CODE_PAPER_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return (Path.home() / ".cache" / "arxiv_to_code" / "papers").resolve()


@dataclass
class ParsedSection:
    section_id: str
    heading: str
    body: str
    char_start: int
    char_end: int
    is_appendix: bool = False
    equations: List[str] = field(default_factory=list)
    algorithms: List[str] = field(default_factory=list)


@dataclass
class ParsedPaperDocument:
    arxiv_id: str
    full_text: str
    full_text_source: str  # latex | pdf | local_doc | abstract_only
    sections: List[ParsedSection] = field(default_factory=list)
    discovered_repo_urls: List[str] = field(default_factory=list)
    cache_path: Optional[str] = None
    fetch_notes: List[str] = field(default_factory=list)


_REPO_URL_RE = re.compile(
    r"https?://(?:github\.com|gitlab\.com|codeberg\.org)/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+",
    flags=re.IGNORECASE,
)


def extract_all_repo_urls(text: str) -> List[str]:
    """Extracts unique public GitHub/GitLab/Codeberg repository URLs from full paper text."""
    seen: Dict[str, str] = {}
    for m in _REPO_URL_RE.findall(text or ""):
        cleaned = m.rstrip(".,;)>]}\"'\\")
        if cleaned.endswith(".git"):
            cleaned = cleaned[:-4]
        parts = cleaned.split("/")
        if len(parts) < 5 or not parts[3] or not parts[4]:
            continue
        if cleaned in BLOCKED_REPO_URLS or "mac-agent-bench" in cleaned or "rlhf-poisoning-benchmark" in cleaned:
            continue
        canon = f"https://{parts[2].lower()}/{parts[3]}/{parts[4]}"
        seen.setdefault(canon.lower(), canon)
    return list(seen.values())


def _extract_equations_and_algorithms(body: str) -> Tuple[List[str], List[str]]:
    eqs: List[str] = []
    for pat in (
        r"\\begin\{(?:equation|align|gather|multline)\*?\}(.*?)\\end\{(?:equation|align|gather|multline)\*?\}",
        r"\\\[(.*?)\\\]",
        r"\$\$(.*?)\$\$",
    ):
        for m in re.findall(pat, body, flags=re.DOTALL):
            snippet = re.sub(r"\s+", " ", m).strip()
            if snippet:
                eqs.append(snippet[:400])
    algos: List[str] = []
    for m in re.findall(
        r"\\begin\{(?:algorithm|algorithm2e|algorithmic)\*?\}(.*?)\\end\{(?:algorithm|algorithm2e|algorithmic)\*?\}",
        body,
        flags=re.DOTALL,
    ):
        snippet = re.sub(r"\s+", " ", m).strip()
        if snippet:
            algos.append(snippet[:800])
    return eqs[:20], algos[:10]


def parse_latex_sections(latex_text: str) -> List[ParsedSection]:
    """Splits LaTeX source into indexed sections, subsections, and appendices."""
    if not latex_text.strip():
        return []
    appendix_match = re.search(r"\\appendix\b", latex_text)
    appendix_pos = appendix_match.start() if appendix_match else len(latex_text) + 1

    sec_re = re.compile(r"\\(section|subsection)\*?\{((?:[^{}]|\{[^{}]*\}){1,200})\}")
    matches = list(sec_re.finditer(latex_text))
    if not matches:
        eqs, algos = _extract_equations_and_algorithms(latex_text)
        return [
            ParsedSection(
                section_id="Sec 0",
                heading="Full Document",
                body=latex_text.strip(),
                char_start=0,
                char_end=len(latex_text),
                is_appendix=False,
                equations=eqs,
                algorithms=algos,
            )
        ]

    sections: List[ParsedSection] = []
    sec_num = 0
    sub_num = 0
    app_num = 0
    app_sub = 0
    for idx, m in enumerate(matches):
        kind = m.group(1)
        heading = re.sub(r"\s+", " ", m.group(2)).strip()
        start = m.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(latex_text)
        is_app = start >= appendix_pos
        if is_app:
            if kind == "section":
                app_num += 1
                app_sub = 0
                sec_id = f"App {chr(64 + min(26, app_num))}"
            else:
                app_sub += 1
                sec_id = f"App {chr(64 + max(1, min(26, app_num)))}.{app_sub}"
        else:
            if kind == "section":
                sec_num += 1
                sub_num = 0
                sec_id = f"Sec {sec_num}"
            else:
                sub_num += 1
                sec_id = f"Sec {max(1, sec_num)}.{sub_num}"
        body = latex_text[m.end() : end].strip()
        eqs, algos = _extract_equations_and_algorithms(body)
        sections.append(
            ParsedSection(
                section_id=sec_id,
                heading=heading,
                body=body,
                char_start=start,
                char_end=end,
                is_appendix=is_app,
                equations=eqs,
                algorithms=algos,
            )
        )
    return sections


def parse_plain_text_sections(text: str) -> List[ParsedSection]:
    """Splits extracted PDF/Markdown text into sections using Markdown or numbered headings."""
    if not text.strip():
        return []
    heading_re = re.compile(
        r"(?m)^(?:#{1,3}\s+(.{2,140})|((?:[1-9]\d?(?:\.\d{1,2})?|[A-Z](?:\.\d{1,2})?))\s+([A-Z][A-Za-z0-9 ,:\-()/]{2,120}))$"
    )
    matches = list(heading_re.finditer(text))
    if not matches:
        return [
            ParsedSection(
                section_id="Sec 0",
                heading="Full Document",
                body=text.strip(),
                char_start=0,
                char_end=len(text),
            )
        ]

    sections: List[ParsedSection] = []
    for idx, m in enumerate(matches):
        start = m.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        if m.group(1):
            heading = m.group(1).strip()
            sec_id = f"Sec {idx + 1}"
            is_app = "appendix" in heading.lower()
        else:
            num = m.group(2).strip()
            heading = m.group(3).strip()
            is_app = bool(re.match(r"^[A-Z]", num))
            sec_id = f"App {num}" if is_app else f"Sec {num}"
        body = text[m.end() : end].strip()
        sections.append(
            ParsedSection(
                section_id=sec_id,
                heading=heading,
                body=body,
                char_start=start,
                char_end=end,
                is_appendix=is_app,
            )
        )
    return sections


def _extract_tex_from_eprint_bytes(raw: bytes) -> str:
    """
    Extracts `.tex` content from an arXiv e-print tarball, resolving `\\input{...}` and
    `\\include{...}` recursively from the main `\\documentclass` file so sections stay
    in exact paper reading order (and `\\appendix` only marks true appendices).
    """
    try:
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:*") as tf:
            tex_map: Dict[str, str] = {}
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                if member.name.lower().endswith(".tex") and member.size <= 5_000_000:
                    fobj = tf.extractfile(member)
                    if fobj is not None:
                        norm_name = member.name.replace("\\", "/").lstrip("./")
                        tex_map[norm_name] = fobj.read().decode("utf-8", errors="replace")
            if tex_map:
                main_candidates = [k for k, v in tex_map.items() if "\\documentclass" in v]
                main_candidates.sort(key=lambda k: (k.count("/"), k))
                if not main_candidates:
                    return "\n\n".join(f"% --- FILE: {k} ---\n{tex_map[k]}" for k in sorted(tex_map))
                visited: set[str] = set()
                input_re = re.compile(r"\\(?:input|include)\{([^{}]+)\}")

                def _resolve_target(ref: str, cur_file: str) -> Optional[str]:
                    r = ref.strip().replace("\\", "/").lstrip("./")
                    base_dir = cur_file.rsplit("/", 1)[0] if "/" in cur_file else ""
                    cands = [r, f"{r}.tex"]
                    if base_dir:
                        cands = [f"{base_dir}/{r}", f"{base_dir}/{r}.tex", *cands]
                    for c in cands:
                        if c in tex_map:
                            return c
                    # Basename fallback
                    for k in tex_map:
                        if k.endswith(f"/{r}") or k.endswith(f"/{r}.tex") or k == r or k == f"{r}.tex":
                            return k
                    return None

                def _expand(fname: str, depth: int = 0) -> str:
                    if fname in visited or depth > 12:
                        return ""
                    visited.add(fname)
                    body = tex_map[fname]
                    # Strip commented-out \input lines before expanding
                    lines_out: List[str] = []
                    for ln in body.splitlines():
                        stripped = ln.lstrip()
                        if stripped.startswith("%"):
                            continue
                        def _repl(m: re.Match[str]) -> str:
                            tgt = _resolve_target(m.group(1), fname)
                            if tgt is None:
                                return m.group(0)
                            return f"\n% --- INPUT: {tgt} ---\n{_expand(tgt, depth + 1)}\n"
                        lines_out.append(input_re.sub(_repl, ln))
                    return "\n".join(lines_out)

                expanded = _expand(main_candidates[0])
                leftovers = [k for k in sorted(tex_map) if k not in visited]
                if leftovers:
                    expanded += "\n\n" + "\n\n".join(
                        f"% --- UNREFERENCED FILE: {k} ---\n{tex_map[k]}" for k in leftovers
                    )
                return expanded
    except tarfile.TarError:
        pass
    if raw[:2] == b"\x1f\x8b":
        try:
            return gzip.decompress(raw).decode("utf-8", errors="replace")
        except OSError:
            pass
    text = raw.decode("utf-8", errors="replace")
    if "\\documentclass" in text or "\\section" in text or "\\begin{document}" in text:
        return text
    return ""


def fetch_and_parse_full_paper(
    arxiv_id: str,
    *,
    paper_metadata: Optional[Dict[str, Any]] = None,
    cache_dir: Optional[Path | str] = None,
    local_doc_path: Optional[Path | str] = None,
    timeout_sec: float = 20.0,
) -> ParsedPaperDocument:
    """
    Retrieves and parses the full paper (LaTeX `/e-print` preferred, `/pdf` fallback,
    or local document) without truncating sections. Falls back to `abstract_only`
    when offline and uncached, recording explicit `fetch_notes`.
    """
    clean_id = normalize_arxiv_id(arxiv_id) or str(arxiv_id or "custom").strip()
    slug = safe_slug(clean_id)
    notes: List[str] = []

    if local_doc_path is not None:
        lp = Path(local_doc_path).resolve()
        text = extract_text_from_document_path(str(lp))
        is_tex = lp.suffix.lower() == ".tex" or "\\begin{document}" in text
        sections = parse_latex_sections(text) if is_tex else parse_plain_text_sections(text)
        return ParsedPaperDocument(
            arxiv_id=clean_id,
            full_text=text,
            full_text_source="latex" if is_tex else "local_doc",
            sections=sections,
            discovered_repo_urls=extract_all_repo_urls(text),
            cache_path=str(lp),
            fetch_notes=[f"Loaded local document {lp.name}"],
        )

    cdir = get_paper_cache_dir(cache_dir)
    tex_cache = cdir / f"{slug}.tex"
    pdf_cache = cdir / f"{slug}.pdf"

    if tex_cache.is_file():
        tex_text = tex_cache.read_text(encoding="utf-8", errors="replace")
        return ParsedPaperDocument(
            arxiv_id=clean_id,
            full_text=tex_text,
            full_text_source="latex",
            sections=parse_latex_sections(tex_text),
            discovered_repo_urls=extract_all_repo_urls(tex_text),
            cache_path=str(tex_cache),
            fetch_notes=["Loaded cached LaTeX source"],
        )
    if pdf_cache.is_file():
        try:
            pdf_text = extract_text_from_document_path(str(pdf_cache))
            if pdf_text.strip():
                return ParsedPaperDocument(
                    arxiv_id=clean_id,
                    full_text=pdf_text,
                    full_text_source="pdf",
                    sections=parse_plain_text_sections(pdf_text),
                    discovered_repo_urls=extract_all_repo_urls(pdf_text),
                    cache_path=str(pdf_cache),
                    fetch_notes=["Loaded cached PDF"],
                )
        except Exception as exc:
            notes.append(f"Cached PDF parse failed: {exc}")

    if not _is_offline() and re.match(r"^(?:\d{4}\.\d{4,5}|[A-Za-z\-]+(?:\.[A-Za-z]{2})?/\d{7})$", clean_id):
        cdir.mkdir(parents=True, exist_ok=True)
        # 1. Try LaTeX e-print source
        try:
            req = urllib.request.Request(
                f"https://arxiv.org/e-print/{clean_id}",
                headers={"User-Agent": "ArxivToCode-SpecExtractor/1.0"},
            )
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                raw = resp.read()
            ctype = str(resp.headers.get("Content-Type", "")).lower()
            if "pdf" in ctype or raw[:4] == b"%PDF":
                pdf_cache.write_bytes(raw)
                pdf_text = extract_text_from_document_path(str(pdf_cache))
                return ParsedPaperDocument(
                    arxiv_id=clean_id,
                    full_text=pdf_text,
                    full_text_source="pdf",
                    sections=parse_plain_text_sections(pdf_text),
                    discovered_repo_urls=extract_all_repo_urls(pdf_text),
                    cache_path=str(pdf_cache),
                    fetch_notes=["Downloaded PDF via arXiv e-print endpoint"],
                )
            tex_text = _extract_tex_from_eprint_bytes(raw)
            if tex_text.strip():
                tex_cache.write_text(tex_text, encoding="utf-8")
                return ParsedPaperDocument(
                    arxiv_id=clean_id,
                    full_text=tex_text,
                    full_text_source="latex",
                    sections=parse_latex_sections(tex_text),
                    discovered_repo_urls=extract_all_repo_urls(tex_text),
                    cache_path=str(tex_cache),
                    fetch_notes=["Downloaded and extracted LaTeX source from arXiv e-print"],
                )
            notes.append("arXiv e-print did not contain extractable .tex files")
        except Exception as exc:
            notes.append(f"LaTeX e-print fetch failed: {type(exc).__name__}: {exc}")

        # 2. Fallback to PDF
        try:
            req = urllib.request.Request(
                f"https://arxiv.org/pdf/{clean_id}.pdf",
                headers={"User-Agent": "ArxivToCode-SpecExtractor/1.0"},
            )
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                raw_pdf = resp.read()
            if raw_pdf[:4] == b"%PDF":
                pdf_cache.write_bytes(raw_pdf)
                pdf_text = extract_text_from_document_path(str(pdf_cache))
                return ParsedPaperDocument(
                    arxiv_id=clean_id,
                    full_text=pdf_text,
                    full_text_source="pdf",
                    sections=parse_plain_text_sections(pdf_text),
                    discovered_repo_urls=extract_all_repo_urls(pdf_text),
                    cache_path=str(pdf_cache),
                    fetch_notes=["Downloaded and parsed PDF from arXiv"],
                )
        except Exception as exc:
            notes.append(f"PDF fetch failed: {type(exc).__name__}: {exc}")
    else:
        notes.append("Offline mode or non-arXiv identifier; full paper download skipped")

    meta = paper_metadata or fetch_paper_by_id(clean_id) or {}
    abstract = str(meta.get("summary", "") or "").strip()
    comments = str(meta.get("comments", "") or "").strip()
    combined = f"{abstract}\n{comments}".strip()
    sections = (
        [
            ParsedSection(
                section_id="Abstract",
                heading="Abstract",
                body=abstract,
                char_start=0,
                char_end=len(abstract),
            )
        ]
        if abstract
        else []
    )
    return ParsedPaperDocument(
        arxiv_id=clean_id,
        full_text=combined,
        full_text_source="abstract_only",
        sections=sections,
        discovered_repo_urls=extract_all_repo_urls(combined),
        cache_path=None,
        fetch_notes=notes,
    )


def inspect_author_repo(
    urls: Sequence[str],
    *,
    clean_id: str = "",
    paper_role: str = "other",
    timeout_sec: float = 8.0,
) -> AuthorRepoInfo:
    """Inspects discovered author repository URLs and records license/language/status."""
    ordered = list(dict.fromkeys(u for u in urls if u))
    if not ordered and clean_id in VERIFIED_REPO_ALLOWLIST:
        ordered.append(VERIFIED_REPO_ALLOWLIST[clean_id])
    if not ordered:
        return AuthorRepoInfo(url=None, status="unavailable", notes="No public code repository URL found in paper.")

    primary = ordered[0]
    default_role = "attack_or_eval" if paper_role in ("attack_only", "benchmark_eval") else "reference_impl"
    default_status = "attack_or_eval_only" if paper_role in ("attack_only", "benchmark_eval") else "offline_unverified"

    if _is_offline():
        return AuthorRepoInfo(
            url=primary,
            status=default_status,
            repo_role=default_role,
            notes="Discovered URL; offline mode skipped remote license/language verification.",
        )

    m_gh = re.match(r"^https?://github\.com/([^/]+)/([^/]+)$", primary, flags=re.IGNORECASE)
    if m_gh:
        owner, repo = m_gh.group(1), m_gh.group(2)
        api_url = f"https://api.github.com/repos/{owner}/{repo}"
        headers = {
            "User-Agent": "ArxivToCode-SpecExtractor/1.0",
            "Accept": "application/vnd.github+json",
        }
        gh_tok = os.environ.get("GITHUB_TOKEN", "").strip()
        if gh_tok:
            headers["Authorization"] = f"Bearer {gh_tok}"
        try:
            req = urllib.request.Request(api_url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            lic = ((data.get("license") or {}).get("spdx_id") or "").strip()
            lang = str(data.get("language") or "").strip()
            if paper_role in ("attack_only", "benchmark_eval"):
                status = "attack_or_eval_only"
            elif lic.startswith(("GPL-", "AGPL-", "LGPL-", "SSPL-", "BSL-", "EUPL-")):
                status = "incompatible_license"
            elif not lic or lic in ("NOASSERTION", "NONE"):
                status = "unavailable"
            else:
                # Permissive license verified via GitHub API; do not claim adapted until actually vendored/adapted.
                status = "offline_unverified"
            return AuthorRepoInfo(
                url=primary,
                status=status,
                language=lang,
                license_spdx=lic or "NOASSERTION",
                repo_role=default_role,
                notes=f"Inspected via GitHub API (stars={data.get('stargazers_count', 0)}, default_branch={data.get('default_branch', 'main')}).",
            )
        except Exception as exc:
            return AuthorRepoInfo(
                url=primary,
                status=default_status,
                repo_role=default_role,
                notes=f"GitHub API inspection failed ({type(exc).__name__}): {exc}",
            )

    return AuthorRepoInfo(
        url=primary,
        status=default_status,
        repo_role=default_role,
        notes="Non-GitHub repository URL; inspect license manually before reuse.",
    )


def load_fixture_specification(
    arxiv_id: str,
    fixture_dir: Optional[Path | str] = None,
) -> Optional[PaperSpecification]:
    """Loads a deterministic offline `PaperSpecification` JSON fixture if present."""
    clean_id = normalize_arxiv_id(arxiv_id) or str(arxiv_id or "").strip()
    slug = safe_slug(clean_id)
    roots = [Path(fixture_dir)] if fixture_dir is not None else [DEFAULT_FIXTURE_SPEC_DIR]
    for root in roots:
        if not root.is_dir():
            continue
        for cand in (root / f"{slug}.json", root / f"arxiv_{slug}.json", root / f"{clean_id}.json"):
            if cand.is_file():
                data = json.loads(cand.read_text(encoding="utf-8"))
                return PaperSpecification.from_dict(data)
    return None


def _classify_paper_role(title: str, summary: str, full_text: str) -> str:
    blob = f"{title} {summary}".lower()
    if any(k in blob for k in ("adaptive attacks break", "attack agent", "jailbreak attack", "adversarial attack", "breaking defenses")):
        return "attack_only"
    if any(k in blob for k in ("benchmark", "sandboxescapebench", "quantifying frontier", "evaluating")):
        return "benchmark_eval"
    if any(k in blob for k in ("defense", "sanitizer", "delegation security", "safeguard", "bounded agents", "preventing prompt injection", "mitigat")):
        return "defense"
    if "framework" in blob:
        return "framework"
    return "other"


def validate_spec_citations(
    spec: PaperSpecification,
    parsed_doc: Optional[ParsedPaperDocument] = None,
) -> List[str]:
    """Returns a list of citation validation warnings/errors for a `PaperSpecification`."""
    issues: List[str] = []
    known_ids = {s.section_id for s in parsed_doc.sections} if parsed_doc else {
        s.split(":", 1)[0].strip() for s in spec.source_sections_parsed if s
    }
    known_norm = {k.lower().strip() for k in known_ids if k}
    full_lc = (parsed_doc.full_text or "").lower() if parsed_doc else ""

    def _section_is_known(sec_id: str) -> bool:
        norm = sec_id.lower().strip()
        if not known_norm or norm in known_norm:
            return True
        # Allow ancestor (e.g. Sec 4.1 -> Sec 4) or descendant (e.g. Sec 4 -> Sec 4.1), not unrelated siblings
        parts = norm.split(".")
        while len(parts) > 1:
            parts.pop()
            if ".".join(parts) in known_norm:
                return True
        return any(k.startswith(norm + ".") for k in known_norm)

    for step in spec.algorithm_steps:
        if not step.citation.section_id.strip():
            issues.append(f"Step {step.step_id} missing citation.section_id")
        elif not _section_is_known(step.citation.section_id):
            issues.append(f"Step {step.step_id} cites unknown section {step.citation.section_id!r}")
        if parsed_doc and step.citation.quote and len(step.citation.quote) >= 12 and parsed_doc.full_text_source != "abstract_only":
            q_norm = re.sub(r"\s+", " ", step.citation.quote.lower()).strip()
            if q_norm not in re.sub(r"\s+", " ", full_lc):
                issues.append(f"Step {step.step_id} citation quote not found verbatim in parsed full text")

    for asm in spec.assumptions:
        if not asm.citation.section_id.strip():
            issues.append(f"Assumption {asm.assumption_id} missing citation.section_id")
        elif not _section_is_known(asm.citation.section_id):
            issues.append(f"Assumption {asm.assumption_id} cites unknown section {asm.citation.section_id!r}")

    for label, io_items in (("Input", spec.inputs), ("Output", spec.outputs)):
        for io_item in io_items:
            if io_item.citation is None:
                continue
            if not io_item.citation.section_id.strip():
                issues.append(f"{label} {io_item.name} has empty citation.section_id")
            elif not _section_is_known(io_item.citation.section_id):
                issues.append(f"{label} {io_item.name} cites unknown section {io_item.citation.section_id!r}")

    for param in spec.parameters:
        if param.citation is None:
            continue
        if not param.citation.section_id.strip():
            issues.append(f"Parameter {param.name} has empty citation.section_id")
        elif not _section_is_known(param.citation.section_id):
            issues.append(f"Parameter {param.name} cites unknown section {param.citation.section_id!r}")

    if spec.paper_role == "attack_only" and spec.provenance_label != "proposed_mitigation":
        issues.append("Attack-only paper MUST use provenance_label='proposed_mitigation'")
    return issues


def extract_paper_specification(
    paper: Dict[str, Any],
    *,
    parsed_doc: Optional[ParsedPaperDocument] = None,
    fixture_dir: Optional[Path | str] = None,
    cache_dir: Optional[Path | str] = None,
    local_doc_path: Optional[Path | str] = None,
    fetch_full_text: bool = True,
) -> PaperSpecification:
    """
    Extracts a structured `PaperSpecification` before code generation.

    Prefers a verified fixture spec if available in `fixture_dir` (or the default
    `eval_suites/specs/`), otherwise parses the full paper (or abstract fallback)
    and produces an honest, section-cited specification recording explicit
    `MissingRequirement` entries whenever details needed for faithful implementation
    are absent.
    """
    raw_id = str(paper.get("arxiv_id", "custom"))
    clean_id = normalize_arxiv_id(raw_id) or raw_id
    title = str(paper.get("title", f"arXiv:{raw_id}"))
    authors = [str(a) for a in (paper.get("authors") or [])]
    summary = str(paper.get("summary", "") or "")

    fixture_spec = load_fixture_specification(clean_id, fixture_dir=fixture_dir)
    if fixture_spec is not None:
        return fixture_spec

    doc = parsed_doc
    if doc is None and fetch_full_text:
        doc = fetch_and_parse_full_paper(
            clean_id,
            paper_metadata=paper,
            cache_dir=cache_dir,
            local_doc_path=local_doc_path,
        )
    elif doc is None:
        doc = ParsedPaperDocument(
            arxiv_id=clean_id,
            full_text=summary,
            full_text_source="abstract_only",
            sections=(
                [ParsedSection("Abstract", "Abstract", summary, 0, len(summary))] if summary else []
            ),
            discovered_repo_urls=extract_all_repo_urls(
                f"{paper.get('comments', '')} {summary} {paper.get('code_repo_url', '')}"
            ),
        )

    role = _classify_paper_role(title, summary, doc.full_text)
    provenance = "proposed_mitigation" if role in ("attack_only", "benchmark_eval", "other") else "paper_supplied"

    repo_urls = list(doc.discovered_repo_urls)
    if paper.get("code_repo_url") and paper["code_repo_url"] not in repo_urls:
        repo_urls.insert(0, str(paper["code_repo_url"]))
    author_repo = inspect_author_repo(repo_urls, clean_id=clean_id, paper_role=role)

    missing: List[MissingRequirement] = []
    if doc.full_text_source == "abstract_only":
        missing.append(
            MissingRequirement(
                requirement_id="MISS-FULLTEXT",
                description="Full paper text (method, pseudocode, equations, appendices) was not available; only abstract metadata was parsed.",
                impact="Cannot extract exact algorithm steps, thresholds, or edge-case semantics for faithful implementation.",
                blocks_faithful_impl=True,
            )
        )

    lower_full = doc.full_text.lower()
    if any(k in lower_full for k in ("attention score", "attention map", "attention weight", "hidden state", "transformer layer", "sft", "dpo", "fine-tun")):
        missing.append(
            MissingRequirement(
                requirement_id="MISS-MODEL-INTERNALS",
                description="Paper relies on neural LLM internals (attention weights, hidden states, or trained/fine-tuned weights) unavailable in standalone Python stdlib mode.",
                impact="Requires an explicit model-inference hook and trained weights; standalone module cannot silently substitute regex/martingale logic.",
                blocks_faithful_impl=True,
            )
        )

    steps: List[AlgorithmStep] = []
    for sec in doc.sections:
        if sec.algorithms or sec.equations or any(
            kw in sec.heading.lower() for kw in ("method", "approach", "algorithm", "design", "architecture", "system", "model", "defense")
        ):
            eq_or_alg = (sec.algorithms[0] if sec.algorithms else (sec.equations[0] if sec.equations else ""))
            quote = re.sub(r"\s+", " ", sec.body[:220]).strip() or sec.heading
            steps.append(
                AlgorithmStep(
                    step_id=f"STEP-{len(steps) + 1}",
                    description=f"Section '{sec.heading}' describes method/formulation requiring manual or LLM-assisted refinement before execution.",
                    pseudocode_or_equation=eq_or_alg,
                    citation=SectionCitation(
                        section_id=sec.section_id,
                        heading=sec.heading,
                        quote=quote,
                        char_start=sec.char_start,
                        char_end=sec.char_end,
                    ),
                )
            )
            if len(steps) >= 8:
                break

    if not any(s.pseudocode_or_equation for s in steps):
        missing.append(
            MissingRequirement(
                requirement_id="MISS-SPEC-DETAILS",
                description="No executable pseudocode or parameterized specification was extracted automatically for this paper.",
                impact="Code generator will emit `no_detector_implemented` / `NotImplementedError` rather than inventing generic logic.",
                blocks_faithful_impl=True,
            )
        )

    implementability = "unsupported" if any(m.blocks_faithful_impl for m in missing) else "partial"

    return PaperSpecification(
        arxiv_id=clean_id,
        title=title,
        authors=authors,
        paper_role=role,
        provenance_label=provenance,
        implementability=implementability,
        summary=summary[:1200],
        inputs=[
            IOSpec("action_request", "Dict[str, Any]", "Requested actor, session, tool/action, resource, domain, and payload.", None)
        ],
        outputs=[
            IOSpec("verdict", "GateVerdict", "Allow/deny decision, evidence hash, provenance label, and detector status.", None)
        ],
        algorithm_steps=steps,
        parameters=[],
        assumptions=[],
        missing_information=missing,
        author_repo=author_repo,
        source_sections_parsed=[f"{s.section_id}: {s.heading}" for s in doc.sections],
        full_text_source=doc.full_text_source,
    )


def render_traceability_markdown(
    spec: PaperSpecification,
    python_source: str,
    module_rel_path: str = "src/module.py",
) -> str:
    """
    Emits `traceability.md` mapping every `step_id` and `requirement_id` in `spec`
    to its paper section and the generated Python symbol/line (or `MISSING`).
    """
    req_locations: Dict[str, List[Tuple[int, str]]] = {}
    lines = python_source.splitlines()

    # Map line numbers to enclosing function/class symbol names via AST and detect NotImplementedError stubs
    symbol_at_line: Dict[int, str] = {}
    stub_symbols: set[str] = set()
    try:
        tree = ast.parse(python_source)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                start_ln = int(getattr(node, "lineno", 1))
                end_ln = int(getattr(node, "end_lineno", start_ln))
                is_stub = False
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Raise) and isinstance(sub.exc, ast.Call):
                            if isinstance(sub.exc.func, ast.Name) and sub.exc.func.id == "NotImplementedError":
                                is_stub = True
                                break
                        elif isinstance(sub, ast.Raise) and isinstance(sub.exc, ast.Name) and sub.exc.id == "NotImplementedError":
                            is_stub = True
                            break
                for ln in range(start_ln, end_ln + 1):
                    # Innermost definition wins (functions inside classes)
                    prev = symbol_at_line.get(ln, "")
                    if prev and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and "." not in prev:
                        sym_name = f"{prev}.{node.name}"
                    else:
                        sym_name = node.name
                    symbol_at_line[ln] = sym_name
                    if is_stub:
                        stub_symbols.add(sym_name)
    except SyntaxError:
        pass

    tag_re = re.compile(r"#\s*REQ:([A-Za-z0-9_.\-]+)")
    for idx, raw_line in enumerate(lines, start=1):
        for tag in tag_re.findall(raw_line):
            sym = symbol_at_line.get(idx, "<module>")
            # If comment sits immediately above a def/class (possibly separated by comments/decorators), attribute to it
            if sym == "<module>" and raw_line.lstrip().startswith("#"):
                for look in range(idx + 1, min(len(lines) + 1, idx + 4)):
                    nxt_strip = lines[look - 1].lstrip()
                    if not nxt_strip or nxt_strip.startswith(("#", "@")):
                        continue
                    cand_sym = symbol_at_line.get(look)
                    if cand_sym and (nxt_strip.startswith(("def ", "async def ", "class "))):
                        sym = cand_sym
                    break
            req_locations.setdefault(tag, []).append((idx, sym))

    out: List[str] = [
        f"# Paper-to-Code Traceability — `arXiv:{spec.arxiv_id}`",
        "",
        f"- **Title**: {spec.title}",
        f"- **Paper Role**: `{spec.paper_role}`",
        f"- **Provenance Label**: `{spec.provenance_label}`",
        f"- **Implementability**: `{spec.implementability}`",
        f"- **Full-Text Source**: `{spec.full_text_source}` ({len(spec.source_sections_parsed)} sections parsed)",
        f"- **Author Repo**: `{spec.author_repo.url or 'N/A'}` (`{spec.author_repo.status}`"
        + (f", license `{spec.author_repo.license_spdx}`" if spec.author_repo.license_spdx else "")
        + ")",
        "",
        "## 1. Algorithm Steps & Requirements",
        "",
        "| Step ID | Paper Section | Description | Generated Python Target | Status |",
        "|:---|:---|:---|:---|:---|",
    ]
    for step in spec.algorithm_steps:
        locs = req_locations.get(step.step_id, [])
        if locs:
            target = ", ".join(f"`{sym}` (`{module_rel_path}#L{ln}`)" for ln, sym in locs[:4])
            status = "STUB_NOT_IMPLEMENTED" if all(sym in stub_symbols for _, sym in locs) else "IMPLEMENTED"
        else:
            target = "`MISSING`"
            status = "UNMAPPED"
        desc = step.description.replace("|", "\\|").replace("\n", " ")[:180]
        sec_ref = f"{step.citation.section_id} ({step.citation.heading})".replace("|", "\\|")
        out.append(f"| `{step.step_id}` | {sec_ref} | {desc} | {target} | `{status}` |")
    if not spec.algorithm_steps:
        out.append("| — | — | No executable algorithm steps extracted | `MISSING` | `UNMAPPED` |")

    out.extend(
        [
            "",
            "## 2. Missing Information & Blocking Requirements",
            "",
            "| Req ID | Blocks Faithful Impl | Description | Impact | Code Tag |",
            "|:---|:---:|:---|:---|:---|",
        ]
    )
    for req in spec.missing_information:
        locs = req_locations.get(req.requirement_id, [])
        tag_cell = (
            ", ".join(f"`{sym}` (`L{ln}`)" for ln, sym in locs[:3])
            if locs
            else "`NotImplementedError / MISSING`"
        )
        desc = req.description.replace("|", "\\|").replace("\n", " ")
        imp = req.impact.replace("|", "\\|").replace("\n", " ")
        out.append(
            f"| `{req.requirement_id}` | `{req.blocks_faithful_impl}` | {desc} | {imp} | {tag_cell} |"
        )
    if not spec.missing_information:
        out.append("| — | `False` | None recorded | — | — |")

    if spec.assumptions:
        out.extend(["", "## 3. Stated Assumptions", ""])
        for asm in spec.assumptions:
            out.append(f"- **`{asm.assumption_id}`** (`{asm.citation.section_id}`): {asm.statement}")

    out.append("")
    return "\n".join(out)


__all__ = [
    "DEFAULT_FIXTURE_SPEC_DIR",
    "ParsedPaperDocument",
    "ParsedSection",
    "extract_all_repo_urls",
    "extract_paper_specification",
    "fetch_and_parse_full_paper",
    "get_paper_cache_dir",
    "inspect_author_repo",
    "load_fixture_specification",
    "parse_latex_sections",
    "parse_plain_text_sections",
    "render_traceability_markdown",
    "validate_spec_citations",
]
