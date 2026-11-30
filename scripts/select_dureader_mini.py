#!/usr/bin/env python3
"""Freeze 100k IDs from positives, independently mined Top-20 IDs and SHA background.

This is the release-producer entry point. Consumers only need the frozen recipe
and rebuild_dureader_mini.py. The mining receipt contains no query text/logits.
"""
import argparse
from collections import Counter
import hashlib
import heapq
import json
from pathlib import Path

try:
    from .rebuild_dureader_mini import json_line, sha
except ImportError:
    from rebuild_dureader_mini import json_line, sha


BACKGROUND_SEED = 'dureader-mini100k-v1-background'


def select(docs, split_dir, prepared_dir, mining_dir, out):
    out = Path(out)
    out.mkdir(exist_ok=False)
    split_dir, prepared_dir, mining_dir = map(Path, (split_dir, prepared_dir, mining_dir))
    complete = json.loads((mining_dir/'mining-complete.json').read_text())
    protocol = json.loads((mining_dir/'mining-protocol.json').read_text())
    if not complete['complete'] or complete['capture_sha256'] != sha(mining_dir/'mined-ids.jsonl'):
        raise ValueError('mining is incomplete or modified')
    roles, positives, counts = {}, set(), {}
    qids_by_split = {}
    for split in ('train', 'dev'):
        query_file = split_dir/f'queries.{split}.jsonl'
        if sha(query_file) != protocol['source_query_sha256'][split]:
            raise ValueError('mining query identity differs')
        queries = [json.loads(line) for line in query_file.read_text().splitlines()]
        ids = [q['qid'] for q in queries]
        if len(set(ids)) != len(ids) or set(ids) & set(roles):
            raise ValueError('duplicate/overlapping queries')
        qids_by_split[split] = ids
        roles.update({q:split for q in ids})
        qrels = [line.split() for line in (split_dir/f'qrels.{split}.tsv').read_text().splitlines()]
        if any(r[0] not in ids or len(r) != 4 or float(r[3]) <= 0 for r in qrels):
            raise ValueError('invalid positive qrels')
        positives.update(r[2] for r in qrels)
        counts[split] = dict(queries=len(ids), qrels=len(qrels))
    required = {d:{'positive'} for d in positives}
    mined_rows = {}
    seen_queries = set()
    for line in (mining_dir/'mined-ids.jsonl').read_text().splitlines():
        row = json.loads(line)
        qid = row['qid']
        if qid in seen_queries or roles.get(qid) != row['split']:
            raise ValueError('mined query coverage differs')
        seen_queries.add(qid)
        for branch, reason in (('lexical','bm25'), ('dense','dense')):
            if len(row[branch]) > 20:
                raise ValueError('mining depth differs')
            for doc in row[branch]:
                d, i = doc['doc_id'], doc['docid']
                if d in mined_rows and mined_rows[d] != i:
                    raise ValueError('mined ID mapping differs')
                mined_rows[d] = i
                required.setdefault(d,set()).add(reason)
    if seen_queries != set(roles) or len(roles) != complete['queries']:
        raise ValueError('mining query universe differs')
    if len(required) >= 100000:
        raise ValueError('mandatory document set exceeds budget')
    needed = 100000 - len(required)
    background, chosen = [], {}
    canonical_hash, indexed_hash = hashlib.sha256(), hashlib.sha256()
    total = 0
    with Path(docs).open('rb') as source:
        for i, line in enumerate(source):
            indexed_hash.update(line)
            row = json.loads(line)
            if row['docid'] != i:
                raise ValueError('source row identity differs')
            d = row['doc_id']
            canonical_hash.update(json_line({k:row[k] for k in ('doc_id','title','text')}))
            if d in required:
                if d in chosen or (d in mined_rows and mined_rows[d] != i):
                    raise ValueError('required ID identity differs')
                chosen[d] = (i, ','.join(sorted(required[d])))
            else:
                h = int.from_bytes(hashlib.sha256((BACKGROUND_SEED+'\0'+d).encode()).digest(),'big')
                item = (-h, i, d)
                if len(background) < needed:
                    heapq.heappush(background, item)
                elif item > background[0]:
                    heapq.heapreplace(background, item)
            total += 1
    if total != 8096668 or canonical_hash.hexdigest() != 'bc67f3ccfe7423c039f04c7a5e7f6eae07a7f722087edf0caa7cfc694a8c45e8':
        raise ValueError('full source corpus identity differs')
    if set(chosen) != set(required) or len(background) != needed:
        raise ValueError('missing mandatory documents or background')
    chosen.update({d:(i,'background') for _,i,d in background})
    ordered = sorted((i,d,reason) for d,(i,reason) in chosen.items())
    (out/'corpus.ids.tsv').write_bytes(''.join(f'{i}\t{d}\t{reason}\n' for i,d,reason in ordered).encode())
    for split, ids in qids_by_split.items():
        (out/f'{split}.qids.txt').write_bytes(('\n'.join(ids)+'\n').encode())
    counts['documents'] = len(ordered)
    reason_counts = Counter(reason for _,_,reasons in ordered for reason in reasons.split(','))
    prepared_manifest = json.loads((prepared_dir/'dataset_manifest.json').read_text())
    recipe = dict(schema_version=1, dataset='dureader-mini100k-v1',
                  release_kind='id-only reconstruction recipe; upstream text not hosted',
                  max_archive_bytes=100*1024*1024,
                  source=dict(documents=total, documents_per_part=2024167, queries=2000, qrels=9839,
                      corpus_sha256=canonical_hash.hexdigest(), indexed_corpus_sha256=indexed_hash.hexdigest(),
                      queries_sha256=sha(prepared_dir/'queries.dev.jsonl'), qrels_sha256=sha(prepared_dir/'qrels.dev.tsv'),
                      passage_map_sha256=prepared_manifest['source_files']['passage_map']['sha256'],
                      archive_sha256='b051d3d966f7b0288aed95a923fc3b706176767d8bdcff8aa8fe5fff84b20662',
                      url=prepared_manifest['source_url']),
                  counts=counts, selection=dict(positive_documents=len(positives), mandatory_union=len(required),
                      reason_counts=dict(reason_counts), background_documents=needed, background_seed=BACKGROUND_SEED,
                      background_policy='smallest SHA256(seed + NUL + external doc_id), excluding mandatory IDs',
                      corpus_order='original full-corpus row order', mining=protocol,
                      mining_capture_sha256=complete['capture_sha256'], producer_sha256=sha(Path(__file__))),
                  selection_files={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(out.iterdir())})
    (out/'recipe.json').write_text(json.dumps(recipe, indent=2)+'\n', encoding='utf-8')
    return recipe


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('docs','split-dir','prepared-dir','mining-dir','out'):
        p.add_argument('--'+name, type=Path, required=True)
    args = p.parse_args()
    result = select(args.docs, args.split_dir, args.prepared_dir, args.mining_dir, args.out)
    print(json.dumps(dict(counts=result['counts'], selection=result['selection']), indent=2))


if __name__ == '__main__':
    main()
