import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from verification.doc_check import SKIPPED, Item, Package, has_example, libraries, missing_examples


class ExamplesTest(unittest.TestCase):
    def test_only_rust_fences_with_content_count(self) -> None:
        text = '```text\noutput\n```\n'
        for info in ('', 'rust', 'rust,edition2024', 'should_panic', 'compile_fail', 'standalone_crate'):
            with self.subTest(info):
                self.assertTrue(has_example(f'{text}~~~{info}\nassert!(true);\n~~~'))
        for docs in (None, text, '```\n\n```', '```rust\nunclosed', '```ignore\nx\n```'):
            with self.subTest(docs):
                self.assertFalse(has_example(docs))

    def test_skipped_examples_in_source(self) -> None:
        for line in ('/// ```ignore', ' //! ~~~rust,no_run', '///```ignore-x86_64'):
            self.assertRegex(line, SKIPPED)
        self.assertNotRegex('/// ```rust\n/// ignore();\n/// ```', SKIPPED)

    def test_trait_impls_inherit_examples_but_inherent_methods_need_their_own(self) -> None:
        def item(number: int, kind: str, value: object = None) -> Item:
            return {
                'id': number,
                'name': kind,
                'inner': {kind: value},
                'docs': None,
                'span': {'filename': 'lib.rs', 'begin': [number, 0]},
            }

        items = [
            item(1, 'module'),
            item(2, 'module'),
            item(3, 'struct'),
            item(4, 'impl', {'trait': {}, 'items': [5]}),
            item(5, 'function'),
            item(6, 'impl', {'trait': None, 'items': [7]}),
            item(7, 'function'),
        ]
        with TemporaryDirectory() as directory:
            path = Path(directory, 'lib.json')
            path.write_text(json.dumps({'root': 1, 'index': {str(x['id']): x for x in items}}), encoding='utf-8')
            self.assertEqual(
                list(missing_examples(path)), ['lib.rs:1: module', 'lib.rs:3: struct', 'lib.rs:7: function']
            )


class LibrariesTest(unittest.TestCase):
    def test_use_cargo_target_names_and_reject_disabled_doctests_across_the_workspace(self) -> None:
        packages: list[Package] = [
            {
                'name': 'repo-reaper-a',
                'targets': [
                    {'name': 'renamed', 'kind': ['lib'], 'doc': True, 'doctest': True},
                    {'name': 'cli', 'kind': ['bin'], 'doc': True, 'doctest': False},
                ],
            },
            {'name': 'repo-reaper-b', 'targets': [{'name': 'b', 'kind': ['lib'], 'doc': True, 'doctest': True}]},
        ]
        self.assertEqual(libraries(packages, ''), {'repo-reaper-a': 'renamed', 'repo-reaper-b': 'b'})
        self.assertEqual(libraries(packages, 'a'), {'repo-reaper-a': 'renamed'})
        with self.assertRaisesRegex(SystemExit, 'no matching'):
            libraries(packages, 'unknown')
        packages[1]['targets'][0]['doctest'] = False
        with self.assertRaisesRegex(SystemExit, 'repo-reaper-b'):
            libraries(packages, 'a')
