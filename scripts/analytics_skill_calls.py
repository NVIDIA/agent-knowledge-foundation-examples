"""Resolve explicit trailing /skill-name calls in API prompts.

This is an API-loader convention, not a pi slash command. load() selects only
named SKILL.md files; snapshot() also freezes catalog-declared reusable
prerequisites. Neither loads per-question contracts, expected operations,
domain recipes or evaluation fixtures.
"""
from pathlib import Path
import hashlib
import json
import re

from analytics_skill_catalog import ROOT, catalog, guidance_files

SUFFIX = re.compile(
    r"^(.*?)(\s+/[a-z][a-z0-9-]*(?:\s+/[a-z][a-z0-9-]*)*)\s*$", re.S
)
EXCLUDED = {"archive", "evals", "benchmark"}


def parse(prompt):
    """Return the business question and explicitly selected canonical names."""
    if not isinstance(prompt, str):
        raise ValueError("prompt must be text")
    match = SUFFIX.fullmatch(prompt)
    if not match:
        raise ValueError("explicit trailing /skill-name required")
    question = match[1].strip()
    data = catalog()
    # Explicit upstream renames retain old prompt spelling in receipts while
    # selecting current canonical files. This does not replay historical bytes.
    renames = data.get('canonical_renames', {})
    names = tuple(renames.get(token[1:], token[1:]) for token in match[2].split())
    if not question or len(names) != len(set(names)):
        raise ValueError("empty question or duplicate skill call")
    if any(name not in data["skills"] for name in names):
        raise ValueError("unknown or noncanonical skill call")
    return question, names


def read_file(relative):
    """Read an active skill or reusable reference, excluding domain recipes."""
    if not isinstance(relative, str) or Path(relative).is_absolute():
        raise ValueError("skill path must be relative text")
    if EXCLUDED.intersection(Path(relative).parts) or Path(relative).name == 'BENCHMARK.md':
        raise ValueError("archive/evaluation material is not active guidance")
    base = (ROOT / "skills").resolve()
    path = base / relative
    try:
        resolved = path.resolve(strict=True)
    except OSError as error:
        raise ValueError("guidance file unavailable") from error
    if path.is_symlink() or not resolved.is_relative_to(base):
        raise ValueError("skill path outside approved tree")
    if not resolved.is_file():
        raise ValueError("guidance file unavailable")
    parts = resolved.relative_to(base).parts
    if EXCLUDED.intersection(parts):
        raise ValueError("archive/evaluation material is not active guidance")
    allowed = set(catalog()["skills"]) | {"shared"}
    if parts[0] not in allowed and resolved != base / "NVIDIA-STACK.md":
        raise ValueError("unregistered guidance tree")
    if resolved.suffix not in (".md", ".yaml", ".json"):
        raise ValueError("not a guidance document")
    if not resolved.is_file() or resolved.stat().st_size > 150000:
        raise ValueError("guidance file absent or too large")
    raw = resolved.read_bytes()
    manifest = json.loads((base / 'upstream-sources.json').read_text())
    source = next((s for s in manifest['sources'] if s['skill'] == parts[0]), None)
    if source is not None:
        relative_file = str(Path(*parts[1:]))
        if source['files'].get(relative_file) != hashlib.sha256(raw).hexdigest():
            raise ValueError('active skill differs from its source pin')
    return resolved, raw.decode('utf-8')


def load(prompt):
    """Load only the SKILL.md files selected by the visible suffixes."""
    question, names = parse(prompt)
    files = [read_file(name + "/SKILL.md") for name in names]
    return question, names, files


def snapshot(prompt, output):
    """Freeze visible selections and catalog-declared reusable dependencies.

    This new protocol loads no step contract. Source pins and exact bytes are
    retained so later skill refreshes cannot relabel an earlier runthrough.
    """
    question, names = parse(prompt)
    manifest_path = ROOT / 'skills/upstream-sources.json'
    manifest_bytes = manifest_path.read_bytes()
    sources = {s['skill']: s for s in json.loads(manifest_bytes)['sources']}
    catalog_bytes = (ROOT / 'skills/catalog.json').read_bytes()
    files = [read_file(str(p.relative_to(ROOT / 'skills'))) for p in guidance_files(names)]
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for index, (path, content) in enumerate(files):
        raw = content.encode('utf-8')
        target = output / f'guidance-{index}.md'
        with target.open('xb') as stream:
            stream.write(raw)
        source = sources.get(path.relative_to(ROOT / 'skills').parts[0])
        records.append({'path': str(path.relative_to(ROOT)), 'snapshot': target.name,
                        'sha256': hashlib.sha256(raw).hexdigest(),
                        'source_commit': source['source_commit'] if source else None,
                        'source_status': source.get('source_status') if source else 'repository_local'})
    if manifest_path.read_bytes() != manifest_bytes or (ROOT / 'skills/catalog.json').read_bytes() != catalog_bytes:
        raise ValueError('skill source/catalog changed during loading')
    receipt = {'protocol': 'explicit_skill_calls_declared_dependencies_v2',
               'prompt': prompt, 'question': question, 'selected_skills': names,
               'upstream_manifest_sha256': hashlib.sha256(manifest_bytes).hexdigest(),
               'catalog_sha256': hashlib.sha256(catalog_bytes).hexdigest(),
               'files': records, 'per_question_contract_loaded': False}
    (output / 'upstream-sources.json').write_bytes(manifest_bytes)
    (output / 'catalog.json').write_bytes(catalog_bytes)
    (output / 'loaded-skills.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return '\n\n'.join('### ' + str(p.relative_to(ROOT)) + '\n' + text for p, text in files), receipt
