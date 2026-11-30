#!/usr/bin/env python3
"""Rebuild a frozen ID-only DuReader subset using locally obtained upstream data.

Standard library only. No network requests or upstream text redistribution.
The recipe directory contains recipe.json, corpus.ids.tsv and train/dev.qids.txt.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def json_line(value, *, ascii=False):
    return (json.dumps(value, ensure_ascii=ascii, separators=(',', ':')) + '\n').encode()


def load_recipe(root):
    root = Path(root)
    recipe = json.loads((root / 'recipe.json').read_text(encoding='utf-8'))
    if recipe['schema_version'] != 1:
        raise ValueError('unsupported recipe version')
    name = recipe['dataset']
    if (not isinstance(name, str) or not name or name in ('.', '..') or
            any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-._' for c in name)):
        raise ValueError('invalid dataset basename')
    for name in ('corpus.ids.tsv', 'train.qids.txt', 'dev.qids.txt'):
        if sha(root / name) != recipe['selection_files'][name]['sha256']:
            raise ValueError('selection checksum mismatch: ' + name)
    selected = {}
    seen_ids = set()
    last = -1
    for line in (root / 'corpus.ids.tsv').read_text(encoding='utf-8').splitlines():
        row, doc_id, reason = line.split('\t')
        row = int(row)
        if not last < row < recipe['source']['documents'] or doc_id in seen_ids or not doc_id:
            raise ValueError('invalid or duplicate selected document')
        if not set(reason.split(',')) <= {'positive', 'bm25', 'dense', 'background'}:
            raise ValueError('invalid selection reason')
        selected[row] = doc_id
        seen_ids.add(doc_id)
        last = row
    if len(selected) != recipe['counts']['documents']:
        raise ValueError('selected document count differs')
    splits = {}
    for split in ('train', 'dev'):
        qids = (root / f'{split}.qids.txt').read_text(encoding='utf-8').splitlines()
        if (len(qids) != len(set(qids)) or not qids or
                any(not q or any(c.isspace() for c in q) for q in qids)):
            raise ValueError('invalid or duplicate query ID')
        if len(qids) != recipe['counts'][split]['queries']:
            raise ValueError('query count differs')
        splits[split] = set(qids)
    if splits['train'] & splits['dev']:
        raise ValueError('query splits overlap')
    return recipe, selected, splits


def prepared_queries(queries, qrels):
    # Keep bytes identical to the project's official normalizer.
    query_bytes = Path(queries).read_bytes()
    qrel_bytes = Path(qrels).read_bytes()
    return query_bytes, qrel_bytes


def official_queries(root):
    query_bytes, qrel_bytes = bytearray(), bytearray()
    seen = set()
    for line in (Path(root) / 'dev/dev.json').read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        qid = row['question_id']
        query_bytes.extend(json_line(dict(qid=qid, query=row['question']), ascii=True))
        for answer in row['answer_paragraphs']:
            doc_id = answer['paragraph_id'].strip()
            if (qid, doc_id) not in seen:
                qrel_bytes.extend(f'{qid} 0 {doc_id} 1\n'.encode())
                seen.add((qid, doc_id))
    return bytes(query_bytes), bytes(qrel_bytes)


def write_queries(stage, query_bytes, qrel_bytes, recipe, splits, selected_ids):
    source = recipe['source']
    if hashlib.sha256(query_bytes).hexdigest() != source['queries_sha256']:
        raise ValueError('source queries checksum mismatch')
    if hashlib.sha256(qrel_bytes).hexdigest() != source['qrels_sha256']:
        raise ValueError('source qrels checksum mismatch')
    queries = [json.loads(line) for line in query_bytes.split(b'\n') if line.strip()]
    if len({q['qid'] for q in queries}) != len(queries):
        raise ValueError('duplicate source query')
    qrels = [line.split() for line in qrel_bytes.decode().splitlines() if line.strip()]
    if len(queries) != source['queries'] or len(qrels) != source['qrels']:
        raise ValueError('source query/qrel count differs')
    for split, ids in splits.items():
        found = [q for q in queries if q['qid'] in ids]
        if {q['qid'] for q in found} != ids:
            raise ValueError('source missing selected queries')
        rows = [r for r in qrels if r[0] in ids]
        if any(len(r) != 4 or r[2] not in selected_ids for r in rows):
            raise ValueError('qrels document missing from selected corpus')
        if len(rows) != recipe['counts'][split]['qrels']:
            raise ValueError('selected qrel count differs')
        (stage / f'queries.{split}.jsonl').write_bytes(b''.join(json_line(q, ascii=True) for q in found))
        (stage / f'qrels.{split}.tsv').write_bytes(''.join(' '.join(r) + '\n' for r in rows).encode())


def corpus_records(path):
    with Path(path).open('rb') as source:
        for i, line in enumerate(source):
            record = json.loads(line)
            if 'docid' in record and record['docid'] != i:
                raise ValueError('indexed corpus row identity differs')
            yield dict(doc_id=record['doc_id'], title=record['title'], text=record['text'])


def official_records(root, selected, recipe):
    root = Path(root)
    if sha(root / 'passage-collection/passage2id.map.json') != recipe['source']['passage_map_sha256']:
        raise ValueError('official passage map checksum mismatch')
    i = 0
    for part in range(4):
        count = 0
        with (root / f'passage-collection/part-{part:02d}').open(encoding='utf-8', newline='') as source:
            for line in source:
                fields = line.rstrip('\r\n').split('\t')
                if len(fields) < 3:
                    raise ValueError('malformed official passage')
                yield dict(doc_id=selected.get(i, ''), title='', text=fields[2]) if i in selected else None
                i += 1
                count += 1
        if count != recipe['source']['documents_per_part']:
            raise ValueError('official shard count differs')


def make_archive(stage, name):
    target = stage / (name + '.tar.gz')
    with target.open('xb') as raw, gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode='w|', format=tarfile.USTAR_FORMAT) as tar:
            for path in sorted(stage.iterdir()):
                if path == target:
                    continue
                data = path.read_bytes()
                info = tarfile.TarInfo(name + '/' + path.name)
                info.size, info.mode, info.mtime = len(data), 0o644, 0
                tar.addfile(info, io.BytesIO(data))
    return target


def rebuild(recipe_dir, out, *, corpus=None, queries=None, qrels=None, official_root=None):
    recipe, selected, splits = load_recipe(recipe_dir)
    out = Path(out)
    if out.exists():
        raise ValueError('output already exists; use a fresh directory')
    if official_root:
        if any(x is not None for x in (corpus, queries, qrels)):
            raise ValueError('choose official-root or prepared inputs')
        query_bytes, qrel_bytes = official_queries(official_root)
        records = official_records(official_root, selected, recipe)
    else:
        if not all(x is not None for x in (corpus, queries, qrels)):
            raise ValueError('prepared inputs require corpus, queries and qrels')
        query_bytes, qrel_bytes = prepared_queries(queries, qrels)
        records = corpus_records(corpus)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.' + out.name + '-', dir=out.parent) as temporary:
        stage = Path(temporary) / 'release'
        stage.mkdir()
        write_queries(stage, query_bytes, qrel_bytes, recipe, splits, set(selected.values()))
        source_hash = hashlib.sha256()
        count = written = 0
        with (stage / 'corpus.jsonl').open('xb') as output:
            for i, record in enumerate(records):
                count += 1
                if record is not None:
                    encoded = json_line(record)
                    if not official_root:
                        source_hash.update(encoded)
                if i in selected:
                    if record is None or record['doc_id'] != selected[i]:
                        raise ValueError('selected row ID differs from recipe')
                    if any(not isinstance(record[k], str) for k in ('doc_id', 'title', 'text')):
                        raise ValueError('invalid document field type')
                    output.write(encoded)
                    written += 1
        if count != recipe['source']['documents'] or written != len(selected):
            raise ValueError('corpus count differs or selected rows absent')
        if not official_root and source_hash.hexdigest() != recipe['source']['corpus_sha256']:
            raise ValueError('source corpus checksum mismatch')
        files = {p.name:dict(bytes=p.stat().st_size, sha256=sha(p)) for p in sorted(stage.iterdir())}
        expected = recipe.get('expected_files')
        if expected is not None and files != expected:
            raise ValueError('rebuilt output checksums differ from frozen release')
        manifest = dict(schema_version=1, dataset=recipe['dataset'], counts=recipe['counts'], files=files,
                        selection_sha256=recipe['selection_files']['corpus.ids.tsv']['sha256'],
                        origin='internal train/dev subsets of official dev; no official test')
        (stage / 'dataset_manifest.json').write_bytes((json.dumps(manifest, ensure_ascii=False, indent=2)+'\n').encode())
        archive = make_archive(stage, recipe['dataset'])
        if archive.stat().st_size > recipe['max_archive_bytes']:
            raise ValueError('archive exceeds release size budget')
        if out.exists():
            raise ValueError('output appeared during build')
        stage.rename(out)
    return dict(manifest=manifest, archive=dict(bytes=(out/archive.name).stat().st_size, sha256=sha(out/archive.name)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recipe-dir', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--official-root', type=Path)
    parser.add_argument('--corpus', type=Path)
    parser.add_argument('--queries', type=Path)
    parser.add_argument('--qrels', type=Path)
    args = parser.parse_args()
    try:
        report = rebuild(args.recipe_dir, args.out, corpus=args.corpus, queries=args.queries,
                         qrels=args.qrels, official_root=args.official_root)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f'rebuild failed: {error}\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
