import unittest

from verification.aeneas.proofs import missing_axiom_reports, stale_diff

REPORT = "info: PostingsKernel/Axioms.lean:35:0: 'repo_reaper_postings_kernel.{}' depends on axioms: [{}]\n"
STANDARD = 'propext, Classical.choice, Quot.sound'


class ProofsTest(unittest.TestCase):
    def test_every_theorem_needs_a_report_with_standard_axioms(self) -> None:
        intersect = REPORT.format('intersect_spec', STANDARD)
        self.assertEqual(missing_axiom_reports(intersect + REPORT.format('union_spec', STANDARD)), [])
        self.assertEqual(missing_axiom_reports(intersect), ['union_spec'])
        self.assertEqual(missing_axiom_reports(intersect + REPORT.format('union_spec', f'{STANDARD}, sorryAx')),
                         ['union_spec'])

    def test_any_difference_makes_the_generated_file_stale(self) -> None:
        self.assertEqual(stale_diff('a\nb\n', 'a\nb\n'), '')
        self.assertIn('-b\n+c\n', stale_diff('a\nb\n', 'a\nc\n'))
        self.assertNotEqual(stale_diff('a\n', 'a'), '')
