"""Pinned official QA data, reproducible history-disjoint splits and inference inputs."""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


DATA = Path('runs/local/official-bench/data')
PROTOCOL = 'official-full-histories-v1'
FROZEN_MEMBERSHIP = 'cb7ac39801143231810087386556514058084bc43cba4d8d69afb5f767bd6290'
CHOICE_SEED = 0
SOURCES = {
    'longmemeval': {
        'dataset': 'LongMemEval-S cleaned',
        'upstream': 'https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned',
        'revision': '98d7416c24c778c2fee6e6f3006e7a073259d48f',
        'filename': 'longmemeval_s_cleaned.json',
        'size': 277383467,
        'sha256': 'd6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442',
    },
    'locomo': {
        'dataset': 'LoCoMo10',
        'upstream': 'https://github.com/snap-research/locomo',
        'revision': '3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376',
        'filename': 'locomo10.json',
        'size': 2805274,
        'sha256': '79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4',
    },
}


def _source_url(benchmark):
    info = SOURCES[benchmark]
    if benchmark == 'longmemeval':
        return '{upstream}/resolve/{revision}/{filename}'.format(**info)
    return 'https://raw.githubusercontent.com/snap-research/locomo/{revision}/data/{filename}'.format(**info)


def _check_file(path, spec):
    if path.stat().st_size != spec['size']:
        raise ValueError(f'Wrong file size: {path}')
    with path.open('rb') as source:
        if file_digest(source, 'sha256').hexdigest() != spec['sha256']:
            raise ValueError(f'SHA-256 differs from the pinned release: {path}')


def _fetch(data_dir, benchmark):
    spec = SOURCES[benchmark]
    final = data_dir / spec['filename']
    if final.exists():
        _check_file(final, spec)
        return
    with NamedTemporaryFile(dir=data_dir, delete=False) as dest:
        temp = Path(dest.name)
    try:
        with urlopen(_source_url(benchmark), timeout=120) as response, temp.open('wb') as out:
            for block in iter(lambda: response.read(1 << 20), b''):
                out.write(block)
        _check_file(temp, spec)
        temp.replace(final)
    finally:
        temp.unlink(missing_ok=True)


def _rows(path):
    """Read the authors' indented top-level JSON array one record at a time."""
    decoder = json.JSONDecoder()
    with path.open(encoding='utf-8') as source:
        if source.read(1) != '[':
            raise ValueError(f'Expected an array in {path}')
        buf = source.read(1 << 20).lstrip()
        while buf and buf[0] != ']':
            while True:
                try:
                    row, end = decoder.raw_decode(buf)
                    break
                except json.JSONDecodeError:
                    block = source.read(1 << 20)
                    if not block:
                        raise
                    buf += block
            yield row
            buf = buf[end:].lstrip()
            if not buf:
                buf = source.read(1 << 20).lstrip()
            if buf.startswith(','):
                buf = buf[1:].lstrip() or source.read(1 << 20).lstrip()
            elif not buf.startswith(']'):
                raise ValueError(f'Missing JSON array delimiter in {path}')
        if not buf.startswith(']'):
            raise ValueError(f'Truncated JSON array in {path}')


def _digest(value):
    data = json.dumps(value, separators=(',', ':'), sort_keys=True, ensure_ascii=False)
    return sha256(data.encode()).hexdigest()


def _norm(text):
    return ' '.join(text.casefold().split())


def _family(session_id):
    # *_abs and answer_* denote construction variants. A segment from the same
    # source conversation may appear as a distractor under a different suffix.
    value = session_id.removeprefix('answer_')
    if value.startswith('ultrachat_'):
        return value  # The number is the conversation ID, not a segment number.
    return re.sub(r'_\d+$', '', value).removesuffix('_abs')


def _history_keys(row):
    qid = row['question_id'].removeprefix('gpt4_').removesuffix('_abs')
    keys = {('question_id', qid), ('question_text', _norm(row['question']))}
    for sid, turns in zip(row['haystack_session_ids'], row['haystack_sessions'], strict=True):
        keys.add(('source', _family(sid)))
        keys.add(('session', _digest([(t['role'], _norm(t['content'])) for t in turns])))
    return keys


def _components(ids, neighbors):
    unseen = set(ids)
    for start in sorted(ids):
        if start not in unseen:
            continue
        unseen.remove(start)
        component = {start}
        stack = [start]
        while stack:
            linked = neighbors[stack.pop()] & unseen
            unseen.difference_update(linked)
            component.update(linked)
            stack.extend(linked)
        yield component


def _longmem_split(rows):
    categories = {}
    holders = defaultdict(set)
    for row in rows:
        qid = row['question_id']
        if qid in categories:
            raise ValueError(f'Duplicate LongMemEval question ID {qid}')
        categories[qid] = row['question_type']
        for key in _history_keys(row):
            holders[key].add(qid)

    neighbors = {qid: set() for qid in categories}
    for linked in holders.values():
        for qid in linked:
            neighbors[qid].update(linked - {qid})
    population_components = sorted((len(c) for c in _components(categories, neighbors)), reverse=True)

    # All decisions use construction IDs, public question types, question text,
    # and history. No answer, support label, prediction, or score enters selection.
    occupied = {'dev': set(), 'validation': set()}
    affected = set()
    for _ in range(2):
        for category in sorted(set(categories.values())):
            for arm, other in (('dev', 'validation'), ('validation', 'dev')):
                options = [q for q, typ in categories.items() if typ == category
                           and q not in occupied['dev'] | occupied['validation']
                           and not neighbors[q].intersection(occupied[other])]
                if not options:
                    raise ValueError(f'Unable to allocate independent {category} item for {arm}')
                qid = min(options, key=lambda q: (len((neighbors[q] | {q}) - affected),
                                                  _digest([PROTOCOL, q])))
                occupied[arm].add(qid)
                affected.update(neighbors[qid] | {qid})
    occupied['test'] = set(categories) - affected
    occupied['quarantine'] = affected - occupied['dev'] - occupied['validation']
    if not occupied['test']:
        raise ValueError('No untouched test histories remain')

    members = {}
    coverage = {}
    for arm, ids in occupied.items():
        coverage[arm] = dict(questions=len(ids), categories=dict(sorted(Counter(categories[q] for q in ids).items())),
                             abstention=sum(q.endswith('_abs') for q in ids))
        for component in _components(ids, neighbors):
            group = f'{arm}:{min(component)}'
            for qid in component:
                members[qid] = dict(split=arm, group=group, category=categories[qid])

    cross = Counter()
    for (kind, _), qs in holders.items():
        sides = {members[q]['split'] for q in qs} - {'quarantine'}
        if len(sides) > 1:
            cross[kind] += 1
    if cross:
        raise ValueError(f'Data leakage between active splits: {cross}')
    return members, dict(
        population_components=population_components, coverage=coverage,
        cross_split_shared_keys=dict(cross),
        unique_key_counts=dict(sorted(Counter(k[0] for k in holders).items())),
        method='First allocate two cases per question type to each of dev and validation, alternating arms. '
               'Minimize incremental number of occupied/neighbour cases, tie-break by SHA-256 of protocol and ID. '
               'Quarantine unselected neighbours, keep all other complete histories for test.',
        grouping_keys=['question ID without gpt4_ and _abs', 'casefolded whitespace-normalized question text',
                       'source session family without answer_, _abs, or segment suffix; keep UltraChat ID intact',
                       'normalized ordered role and content of the entire session (no date or evidence flags)'],
    )


def _locomo_members(rows):
    members = {}
    groups = set()
    for sample in rows:
        group = sample['sample_id']
        if group in groups:
            raise ValueError(f'Duplicate LoCoMo sample ID {group}')
        groups.add(group)
        for index, qa in enumerate(sample['qa']):
            members[f'{group}:{index}'] = dict(split='external', group=group, category=qa['category'])
    return members, dict(conversations=len(groups), questions=len(members), choice_seed=CHOICE_SEED,
                         categories=dict(sorted(Counter(m['category'] for m in members.values()).items())))


def prepare(data_dir=DATA, *, download=False):
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    manifest = dict(protocol=PROTOCOL, sources={}, members={}, audit={})
    for benchmark, spec in SOURCES.items():
        if download and not (root / spec['filename']).exists():
            _fetch(root, benchmark)
        path = root / spec['filename']
        _check_file(path, spec)
        manifest['sources'][benchmark] = dict(**spec, url=_source_url(benchmark))
        build = _longmem_split if benchmark == 'longmemeval' else _locomo_members
        manifest['members'][benchmark], manifest['audit'][benchmark] = build(_rows(path))
    manifest['membership_sha256'] = _digest(manifest['members'])
    if manifest['membership_sha256'] != FROZEN_MEMBERSHIP:
        raise ValueError('Recomputed membership differs from the preregistered frozen split')
    result = root / 'manifest.json'
    content = json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + '\n'
    with NamedTemporaryFile('w', encoding='utf-8', dir=root, delete=False) as f:
        pending = Path(f.name)
        try:
            f.write(content)
            f.flush()
            try:
                os.link(pending, result)
            except FileExistsError:
                if result.read_text(encoding='utf-8') != content:
                    raise ValueError(f'Existing frozen manifest differs from recomputation: {result}')
        finally:
            pending.unlink(missing_ok=True)
    return manifest


def _source_and_members(data_dir, benchmark, split):
    allowed = {'longmemeval': ('dev', 'validation', 'test', 'quarantine'), 'locomo': ('external',)}
    if benchmark not in allowed or (split is not None and split not in allowed[benchmark]):
        raise ValueError(f'Unsupported benchmark/split: {benchmark}/{split}')
    root = Path(data_dir)
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    if (manifest['protocol'] != PROTOCOL or manifest['membership_sha256'] != FROZEN_MEMBERSHIP
            or _digest(manifest['members']) != FROZEN_MEMBERSHIP):
        raise ValueError('Invalid frozen data manifest')
    source = root / SOURCES[benchmark]['filename']
    _check_file(source, SOURCES[benchmark])
    return source, manifest['members'][benchmark]


def _longmem_history(row):
    chunks = []
    for index, (date, turns) in enumerate(zip(row['haystack_dates'], row['haystack_sessions'], strict=True), 1):
        # Ordinals preserve boundaries. The raw IDs encode answer-bearing status.
        lines = [f'Session {index} | {date}']
        lines.extend(f'{turn["role"]}: {turn["content"]}' for turn in turns)
        chunks.append('\n'.join(lines))
    return chunks


def _locomo_history(conversation):
    chunks = []
    sessions = sorted(int(k.removeprefix('session_')) for k in conversation if re.fullmatch(r'session_\d+', k))
    for n in sessions:
        lines = [f'Session {n} | {conversation[f"session_{n}_date_time"]}',
                 f'Participants: {conversation["speaker_a"]} and {conversation["speaker_b"]}']
        for turn in conversation[f'session_{n}']:
            text = f'[{turn["dia_id"]}] {turn["speaker"]}: {turn["text"]}'
            if turn.get('blip_caption'):
                text += f' [Image caption: {turn["blip_caption"]}]'
            lines.append(text)
        chunks.append('\n'.join(lines))
    return chunks


def iter_cases(data_dir, benchmark, *, split=None):
    """Yield task-facing histories/questions and administrative grouping metadata."""
    source, members = _source_and_members(data_dir, benchmark, split)
    if benchmark == 'longmemeval':
        for row in _rows(source):
            qid = row['question_id']
            member = members[qid]
            if split is None or member['split'] == split:
                yield dict(id=qid, benchmark=benchmark, **member, top_n=5,
                           question=f'Question date: {row["question_date"]}\n{row["question"]}',
                           history=_longmem_history(row))
        return
    from .benchmark_scoring import locomo_question
    for sample in _rows(source):
        history = _locomo_history(sample['conversation'])
        for index, qa in enumerate(sample['qa']):
            qid = f'{sample["sample_id"]}:{index}'
            question, _ = locomo_question(qa, qid, seed=CHOICE_SEED, upstream=Path(data_dir).parent / 'upstream')
            yield dict(id=qid, benchmark=benchmark, **members[qid], top_n=5, question=question,
                       history=list(history))


def iter_gold(data_dir, benchmark, *, split=None):
    """Scoring only. Each row is {id, raw, choice_map, group, split, category}."""
    source, members = _source_and_members(data_dir, benchmark, split)
    if benchmark == 'longmemeval':
        for raw in _rows(source):
            qid = raw['question_id']
            if split is None or members[qid]['split'] == split:
                yield dict(id=qid, raw=raw, choice_map=None, **members[qid])
        return
    from .benchmark_scoring import locomo_question
    for sample in _rows(source):
        for index, raw in enumerate(sample['qa']):
            qid = f'{sample["sample_id"]}:{index}'
            _, choices = locomo_question(raw, qid, seed=CHOICE_SEED, upstream=Path(data_dir).parent / 'upstream')
            yield dict(id=qid, raw=raw, choice_map=choices, **members[qid])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DATA)
    parser.add_argument('--download', action='store_true', help='fetch missing pinned upstream releases')
    args = parser.parse_args()
    manifest = prepare(args.data_dir, download=args.download)
    print(json.dumps(dict(membership_sha256=manifest['membership_sha256'], audit=manifest['audit']), indent=2))
