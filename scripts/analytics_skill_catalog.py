"""Canonical selectable skills and explicit legacy expansion (standard library only)."""
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT/'skills/catalog.json'


def catalog():
    return json.loads(CATALOG.read_text())


def expand_names(names):
    if not isinstance(names, (list, tuple)) or any(not isinstance(n, str) or not re.fullmatch(r'[a-z][a-z0-9-]*', n) for n in names):
        raise ValueError('invalid skill names')
    if len(set(names)) != len(names):
        raise ValueError('duplicate skill names')
    data = catalog(); selected = []
    for name in names:
        if name in data['retired_operators']:
            raise ValueError(f'{name} is not a selectable skill; see {data["retired_operators"][name]}')
        targets = [name] if name in data['skills'] else data['legacy_names'].get(name)
        if not targets:
            raise ValueError(f'Unknown workflow skill: {name}')
        for target in targets:
            if target not in data['skills']:
                raise ValueError('invalid catalog migration target')
            if target not in selected:
                selected.append(target)
    return tuple(selected)


def canonical_name(name):
    names = expand_names([name])
    if len(names) != 1:
        raise ValueError(f'{name} expands to {names}; select an explicit backend or expand the guidance set')
    return names[0]


def guidance_files(names):
    data = catalog()
    paths = [ROOT/'skills/NVIDIA-STACK.md']
    for name in expand_names(names):
        paths += [ROOT/'skills'/name/'SKILL.md']
        paths += [ROOT/'skills'/relative for relative in data['skills'][name]['references']]
    result = []
    for path in paths:
        if path.resolve() != path or not path.resolve().is_relative_to((ROOT/'skills').resolve()):
            raise ValueError('guidance outside approved tree')
        if (ROOT/'skills/archive') in path.parents:
            raise ValueError('archived skills are not active guidance')
        if not path.is_file():
            raise ValueError(f'missing declared guidance dependency: {path}')
        if path not in result:
            result.append(path)
    return tuple(result)


def resolve_reference(relative):
    """Resolve a retained config pointer, recording current paths at the caller.

    Unlike routing, historical references may point at moved operator tooling.
    This never recreates historical contents or adds an operator to the catalog.
    """
    if (not isinstance(relative, str) or '..' in Path(relative).parts
            or not relative.startswith(('skills/', 'evals/operators/'))):
        raise ValueError('invalid reference path')
    if relative.startswith('skills/archive/'):
        raise ValueError('archived skills are not active guidance')
    data = catalog()
    relative = data.get('legacy_references', {}).get(relative, relative)
    for old, new in data.get('canonical_renames', {}).items():
        prefix = f'skills/{old}/'
        if relative.startswith(prefix):
            relative = f'skills/{new}/' + relative[len(prefix):]
            break
    path = ROOT/relative
    if path.resolve() != path or not path.resolve().is_relative_to(ROOT):
        raise ValueError('reference outside repository')
    match = re.fullmatch(r'skills/([a-z][a-z0-9-]*)/SKILL\.md', relative)
    if not match:
        if path.is_file():
            return (path,)
        raise ValueError(f'unresolved reference: {relative}')
    name = match[1]; data = catalog()
    if name in data['retired_operators']:
        result = ROOT/data['retired_operators'][name]
        if result.resolve() != result or not result.resolve().is_relative_to(ROOT) or not result.is_file():
            raise ValueError('missing or unsafe moved operator reference')
        return (result,)
    return guidance_files([name])


def file_hashes(paths):
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def bundle_hash(paths):
    # Hash identities and exact content, not concatenation with ambiguous boundaries.
    return hashlib.sha256(json.dumps(file_hashes(paths), sort_keys=True).encode()).hexdigest()
