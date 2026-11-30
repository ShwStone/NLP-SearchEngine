"""Small, dependency-free checks for the published subset reconstruction tool."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from scripts.rebuild_dureader_mini import json_line, rebuild, sha


class MiniRebuildTests(unittest.TestCase):
    def fixture(self, root):
        recipe_dir = root / 'recipe'
        recipe_dir.mkdir()
        documents = [dict(doc_id=f'p{i}', title='', text=f'段落 {i}') for i in range(8)]
        corpus = root / 'corpus.jsonl'
        corpus.write_bytes(b''.join(json_line(row) for row in documents))
        queries = root / 'queries.jsonl'
        queries.write_bytes(b''.join(json_line(dict(qid=q, query=text), ascii=True)
                           for q, text in [('q1','查询\t一\n'), ('q2','查询二'), ('q3','holdout')]))
        qrels = root / 'qrels.tsv'
        qrels.write_bytes(b'q1 0 p0 1\nq2 0 p2 1\nq2 0 p3 1\nq3 0 p7 1\n')
        (recipe_dir / 'corpus.ids.tsv').write_text('0\tp0\tpositive\n2\tp2\tpositive,bm25\n3\tp3\tpositive\n5\tp5\tdense\n6\tp6\tbackground\n')
        (recipe_dir / 'train.qids.txt').write_text('q1\n')
        (recipe_dir / 'dev.qids.txt').write_text('q2\n')
        official = root / 'official'
        (official / 'passage-collection').mkdir(parents=True)
        (official / 'dev').mkdir()
        mapping = official / 'passage-collection/passage2id.map.json'
        mapping.write_text(json.dumps({str(i):f'p{i}' for i in range(8)}))
        for i in range(4):
            (official / f'passage-collection/part-{i:02d}').write_text(
                ''.join(f'-\t\t段落 {j}\tnull\n' for j in range(2*i,2*i+2)), encoding='utf-8')
        (official / 'dev/dev.json').write_text('\n'.join(json.dumps(dict(
            question_id=q['qid'], question=q['query'], answer_paragraphs=[dict(paragraph_id=d) for d in docs]))
            for q, docs in zip([json.loads(x) for x in queries.read_bytes().splitlines()], [['p0'],['p2','p3'],['p7']]))+'\n')
        recipe = dict(schema_version=1, dataset='mini-test-v1', max_archive_bytes=1000000,
                      source=dict(documents=8, documents_per_part=2, queries=3, qrels=4,
                                  corpus_sha256=sha(corpus), queries_sha256=sha(queries),
                                  qrels_sha256=sha(qrels), passage_map_sha256=sha(mapping)),
                      counts=dict(documents=5, train=dict(queries=1,qrels=1), dev=dict(queries=1,qrels=2)),
                      selection_files={p.name:dict(sha256=sha(p)) for p in recipe_dir.iterdir()})
        self.save(recipe_dir, recipe)
        return recipe_dir, recipe, dict(corpus=corpus, queries=queries, qrels=qrels), official

    def save(self, directory, recipe):
        (directory / 'recipe.json').write_text(json.dumps(recipe), encoding='utf-8')

    def test_rebuild_preserves_ids_qrels_and_control_characters(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rd, recipe, inputs, _ = self.fixture(root)
            report = rebuild(rd, root/'out', **inputs)
            rows = [json.loads(x) for x in (root/'out/corpus.jsonl').read_bytes().splitlines()]
            self.assertEqual([r['doc_id'] for r in rows], ['p0','p2','p3','p5','p6'])
            self.assertEqual(json.loads((root/'out/queries.train.jsonl').read_bytes())['query'], '查询\t一\n')
            self.assertEqual((root/'out/qrels.dev.tsv').read_bytes(), b'q2 0 p2 1\nq2 0 p3 1\n')
            self.assertNotIn('q3', (root/'out/queries.dev.jsonl').read_text())
            self.assertEqual(report['manifest']['counts'], recipe['counts'])

    def test_frozen_raw_and_prepared_builds_are_identical(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rd, recipe, inputs, official = self.fixture(root)
            first = rebuild(rd, root/'first', **inputs)
            recipe['expected_files'] = first['manifest']['files']
            self.save(rd, recipe)
            second = rebuild(rd, root/'second', official_root=official)
            self.assertEqual(first, second)
            self.assertEqual((root/'first/mini-test-v1.tar.gz').read_bytes(), (root/'second/mini-test-v1.tar.gz').read_bytes())

    def test_indexed_corpus_is_canonicalized(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rd, _, inputs, _ = self.fixture(root)
            corpus = inputs['corpus']
            rows = [json.loads(x) for x in corpus.read_bytes().splitlines()]
            corpus.write_bytes(b''.join(json_line(dict(docid=i, **row)) for i,row in enumerate(rows)))
            self.assertEqual(rebuild(rd, root/'out', **inputs)['manifest']['counts']['documents'], 5)

    def test_tampered_source_or_recipe_leaves_no_release(self):
        for target in ('queries', 'qrels', 'corpus', 'selection'):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                rd, _, inputs, _ = self.fixture(root)
                path = rd/'corpus.ids.tsv' if target == 'selection' else inputs[target]
                path.write_bytes(path.read_bytes().replace(b'p0',b'xx') if target != 'queries' else path.read_bytes()+b'\n')
                with self.assertRaises(ValueError):
                    rebuild(rd, root/'out', **inputs)
                self.assertFalse((root/'out').exists())
                self.assertFalse(list(root.glob('.out-*')))

    def test_bad_selected_output_hash_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rd, recipe, inputs, _ = self.fixture(root)
            first = rebuild(rd, root/'first', **inputs)
            recipe['expected_files'] = copy.deepcopy(first['manifest']['files'])
            recipe['expected_files']['corpus.jsonl']['sha256'] = '0'*64
            self.save(rd, recipe)
            with self.assertRaisesRegex(ValueError, 'output checksums'):
                rebuild(rd, root/'out', **inputs)
            self.assertFalse((root/'out').exists())

    def test_missing_positive_and_overlapping_queries_rejected(self):
        for change in ('positive', 'overlap', 'duplicate'):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                rd, recipe, inputs, _ = self.fixture(root)
                path = rd / ('corpus.ids.tsv' if change != 'overlap' else 'dev.qids.txt')
                content = path.read_text()
                if change == 'positive':
                    content = content.replace('0\tp0\tpositive', '1\tp1\tpositive')
                elif change == 'duplicate':
                    content = content.replace('2\tp2', '2\tp0')
                else:
                    content = 'q1\n'
                path.write_text(content)
                recipe['selection_files'][path.name]['sha256'] = sha(path)
                self.save(rd, recipe)
                with self.assertRaises(ValueError):
                    rebuild(rd, root/'out', **inputs)
                self.assertFalse((root/'out').exists())

    def test_archive_name_cannot_escape_release_directory(self):
        for name in ('../escape', '/tmp/escape', '..', 'bad\\name', ''):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                rd, recipe, inputs, _ = self.fixture(root)
                recipe['dataset'] = name
                self.save(rd, recipe)
                with self.assertRaisesRegex(ValueError, 'basename'):
                    rebuild(rd, root/'out', **inputs)
                self.assertFalse((root/'out').exists())

    def test_existing_output_preserved_and_budget_enforced(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rd, recipe, inputs, _ = self.fixture(root)
            (root/'existing').mkdir()
            (root/'existing/keep').write_text('keep')
            with self.assertRaisesRegex(ValueError, 'already exists'):
                rebuild(rd, root/'existing', **inputs)
            self.assertEqual((root/'existing/keep').read_text(), 'keep')
            recipe['max_archive_bytes'] = 1
            self.save(rd, recipe)
            with self.assertRaisesRegex(ValueError, 'size budget'):
                rebuild(rd, root/'out', **inputs)
            self.assertFalse((root/'out').exists())


if __name__ == '__main__':
    unittest.main()
