import unittest
from cv_homework.course8_edit import analyze,splice,decode,distance,hints
from cv_homework.course8 import instruction

class TestEdit(unittest.TestCase):
    def test_missing(self):
        task='handover_block'
        old=['grasp_left','carry_right_pad','open_left']
        self.assertEqual(analyze(task,old)['issues'][0]['kind'],'missing_grasp')
        self.assertIn('symbolic_conflicts',hints(task,[old],{},'Code'))
        for mode in ('B2','B3','Vision'):
            self.assertNotIn('symbolic_conflicts',instruction(task,[],[old],{},mode))
        with self.assertRaises(ValueError):
            decode(task,dict(keep=[],insert=['open_left']),old,'Code')
        self.assertEqual(decode(task,dict(keep=old[:1],insert=[]),old,'Ours'),old[:1])

    def test_splice(self):
        self.assertEqual(splice(['a','b'],dict(start=1,delete=1,insert=['c'])),['a','c'])
        self.assertEqual(distance(['a','b'],['a','c','d']),2)
        for start in (-1,True,2):
            with self.assertRaises(ValueError):
                splice(['a'],dict(start=start,delete=0,insert=[]))
        with self.assertRaises(ValueError):
            decode('click_bell',dict(start=0,delete=1,insert=['eval()']),['down_left'],'Vision')

    def test_anchor(self):
        task='click_bell'
        old=['approach_right','down_right']
        log={'alarm':True,'head_RGB_before_after_step':1}
        self.assertEqual(hints(task,[old],log,'Ours')['inspect'],0)
        self.assertEqual(hints(task,[old],log,'Vision')['inspect'],1)
        self.assertEqual(analyze(task,['down_left'])['issues'][0]['kind'],'alignment')
        self.assertTrue(analyze('pick_dual_bottles',['grasp_both'])['issues'])

