import unittest
from unittest.mock import patch
from cv_homework import v9_search as s,v9_suite as runner
T='handover_block'
B='click_bell'
D='pick_dual_bottles'

class DependencyTest(unittest.TestCase):
    def test_deleted_link(self):
        g=s.graph(D,['grasp_both','open_both','lift_both'])
        self.assertIn([2,'held:both',1],g['flaws'])
        self.assertIn(1,s.cone(g,{},3)[0])
    def test_goal(self):
        self.assertTrue(s.graph(B,['approach_right','down_left'])['flaws'])
        self.assertFalse(s.graph(B,['approach_right','down_right'])['flaws'])
        self.assertTrue(s.graph(B,['approach_right','down_right','down_right_short'])['flaws'])
        self.assertTrue(s.graph(T,['grasp_left','open_left','grasp_right','carry_right_pad','open_right'])['flaws'])
    def test_protected_support(self):
        prefix=['grasp_left','carry_left_exchange','open_left']
        self.assertIn('support_lost',[x[1] for x in s.graph(T,prefix)['flaws']])
    def test_dynamic(self):
        old=['grasp_left','carry_right_pad']
        result=s.search(T,[old],{'moves':[[0,False]]})
        self.assertIn(0,result['focus'])
        self.assertTrue(any(x['steps'][0]!=old[0] for x in result['candidates']))
        self.assertTrue(any(x['risks'] for x in result['candidates']))
        self.assertTrue(any(not x['risks'] for x in result['candidates']))
    def test_edits(self):
        old=['grasp_both','lift_both','carry_both_targets']
        kinds={k for _,k in s.local(old,[0,1,2],s.schemas(D)[0])}
        self.assertEqual(kinds,{'insert','delete','replace','reorder','parameter'})
        for seq,_ in s.local(old,[0,1,2],s.schemas(D)[0]):
            self.assertEqual(s.apply(old,s.edits(old,seq)),seq)
    def test_accountable(self):
        old=['grasp_both']
        result=s.search(D,[old],{})
        menu=runner.menu_for(D,old,result,{})
        self.assertTrue(menu)
        with self.assertRaises(ValueError):s.select(D,old,menu,dict(id=0,change='bad'))
        with self.assertRaises(ValueError):s.select(D,old,menu,dict(id=True,change='bad'))
        seq=s.select(D,old,menu,dict(id=0,change=menu[0]['change']))
        self.assertNotIn(seq,[r['steps'] for r in s.search(D,[seq,old],{})['candidates']])
    def test_no_rollouts(self):
        with patch.object(runner.agent,'execute',side_effect=AssertionError):
            for task,old in [(D,['grasp_both']),(B,['down_left']),(T,['grasp_left','open_left'])]:
                rows=s.search(task,[old],{})['candidates']
                self.assertTrue(rows)
                for r in rows:self.assertFalse(s.graph(task,r['steps'])['flaws'])
    def test_vision(self):
        old=['grasp_both','lift_both','carry_both_targets']
        a=s.search(D,[old],{})
        b=s.search(D,[old],dict(alarm=True,head_RGB_before_after_step=1,RGB_heuristics_unconfirmed={'no_rise':.8}))
        self.assertNotEqual(a['focus'],b['focus'])
        self.assertTrue(any(r['terms']['visual'] for r in b['candidates']))
    def test_filter(self):
        r=dict(events=[dict(index=0,move_returned=False,before={'hidden':1},after={})],plan_failure_index=0)
        log,images=runner.review(D,['grasp_both'],None,r,'NoVision',None)
        self.assertEqual(set(log),{'success','moves','exception','statement'})
        self.assertFalse(images)
        self.assertEqual(runner.review(D,[],None,r,'Resample',None),({},[]))

