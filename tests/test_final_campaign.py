import copy
import json
from pathlib import Path
import unittest
from runs.final_campaign import mbpp_sweep, build_recipes, parent_recipes, recipe_id
from mixture_optimization.sampling import simplex_key
from scripts.run_experiment import training_command


class FinalCampaignTests(unittest.TestCase):
    def test_all_parent_designs_have_global_coverage(self):
        q=[.014495523992048292,.17841766977464094,2.0080848878612596e-08,.6630664845518779,.14379045056255257,.00022985103803150724]
        obs=[{'q':q,'q_id':'q-4a8396369515e7c474c6','scores_pp':{'overall':46}}]
        import numpy as np
        rng=np.random.default_rng(42)
        obs += [{'q':v.tolist(),'q_id':recipe_id(v),'scores_pp':{'overall':40-i}} for i,v in enumerate(rng.dirichlet(np.ones(6),size=8))]
        sampling={'alphas':[.3,1,3],'draws_per_alpha':300,'face_draws_per_support':3,'draws_per_level_per_alpha':3,'fixed_levels':{'mbpp':[0,.001,.01]}}
        shared,q,selector,allowed=build_recipes(obs,sampling,433)
        for index in range(11):
            rows=parent_recipes(shared,q,selector,allowed,index)
            self.assertEqual(len(rows),81)
            self.assertEqual(len({simplex_key(r['q']) for r in rows[:77]}),77)
            self.assertEqual(sum(r['category'].startswith('global') for r in rows),36)

    def test_mbpp_preserves_nonmbpp_ratios(self):
        q=[.014495523992048292,.17841766977464094,2.0080848878612596e-08,.6630664845518779,.14379045056255257,.00022985103803150724]
        sweep=mbpp_sweep(q);self.assertEqual(len(sweep),13)
        for row in sweep:
            self.assertAlmostEqual(sum(row['q']),1)
            self.assertEqual(row['q'][3],row['mbpp'])
            if row['mbpp']<1:
                self.assertAlmostEqual(row['q'][1]/row['q'][0],q[1]/q[0])
        self.assertNotEqual(simplex_key(sweep[8]['q']),simplex_key(q))

    def test_explicit_save_steps_leave_schedule_unchanged(self):
        config={'architecture':{'context_length':1024},'runtime':{'num_gpus':8},'sft':{
          'iterations':148,'batch_size':512,'device_batch_size':16,'eval_every':200,'eval_tokens':524288,
          'save_every':-1,'save_steps':[10,20,35,50,75,100,125],'optimization':{'warmdown_ratio':.5},
          'load_optimizer':1,'mixture_proportions':{'mbpp':1},'pool_margin':1.1,'repeat_to_iterations':True}}
        parent=type('Parent',(),{'tag':'parent','step':7246})()
        cmd=training_command(config,'sft','child',parent)
        self.assertEqual(cmd[cmd.index('--num-iterations')+1],'148')
        self.assertEqual(cmd[cmd.index('--warmdown-ratio')+1],'0.5')
        self.assertEqual(cmd[-8:],['--save-steps','10','20','35','50','75','100','125'])


if __name__=='__main__':unittest.main()
