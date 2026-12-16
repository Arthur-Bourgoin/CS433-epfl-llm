import unittest
import hashlib
import overnight_filters
from runs.overnight_screen import matrix
from runs.overnight_decision import decision


class OvernightMatrixTests(unittest.TestCase):
    def test_filter_missing_is_error_and_does_not_change_text(self):
        text='original training text'
        key=hashlib.sha256(text.encode()).digest()
        try:
            overnight_filters.DECISIONS={key:True}
            self.assertTrue(overnight_filters.selected(text,{}))
            overnight_filters.DECISIONS[key]=False
            self.assertFalse(overnight_filters.selected(text,{}))
            with self.assertRaises(KeyError):overnight_filters.selected('unknown',{})
        finally:overnight_filters.DECISIONS=None
        with self.assertRaises(RuntimeError):overnight_filters.selected(text,{})

    def test_dataset_gate_requires_matched_evidence(self):
        aliases,reason=decision([])
        self.assertIsNone(aliases)
        rows=[{'case':key,'mean':{'overall':0},'median':{'overall':0},'wins':8}
              for key in reason['missing']]
        aliases,reason=decision(rows)
        self.assertEqual(aliases['finemath'],'finemath_joint64')
        rows[0]['mean']['overall']=.8
        aliases,reason=decision(rows)
        self.assertIsNone(aliases)

    def test_select_one_supported_change_only(self):
        _,reason=decision([])
        rows=[{'case':key,'mean':{'overall':0},'median':{'overall':0},'wins':8} for key in reason['missing']]
        for r in rows:
            if r['case'].startswith('finemath-75'):
                r.update(mean={'overall':1.5},median={'overall':1},wins=14)
        aliases,reason=decision(rows)
        self.assertEqual(aliases['finemath'],'overnight_finemath_75')
        self.assertEqual(aliases['fineweb'],'fineweb_edu2_joint15')

    def test_exact_matrix_and_one_source_at_a_time(self):
        rows=matrix()
        self.assertEqual(len(rows),25)
        self.assertEqual(len({r['id'] for r in rows}),25)
        self.assertEqual(sum(r['source']=='finemath' for r in rows),8)
        self.assertEqual(sum(r['source']=='fineweb' for r in rows),10)
        self.assertEqual(sum(r['source']=='codeparrot' for r in rows),7)
        for row in rows:
            self.assertAlmostEqual(sum(row['p']),1)
            self.assertGreaterEqual(row['p'][1],.6)
            self.assertLessEqual(row['p'][0],.2)


if __name__=='__main__':unittest.main()
