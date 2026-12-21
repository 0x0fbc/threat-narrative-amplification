import json,tempfile,unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from design import Scenario
import runner

@contextmanager
def workspace_temp():
    base=(Path(__file__).resolve().parent/'.test_tmp').resolve()
    base.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base) as folder:
        if not Path(folder).resolve().is_relative_to(base):
            raise ValueError('Test cleanup target escaped its workspace')
        yield folder

class SmallDesign:
    def __init__(self):
        self.scenarios=[Scenario('mini0','M1',.15,.8,2.5,0.,'neither',n=80,degree=8,graphs=1,draws=1),
                        Scenario('mini1','M1',.15,.8,2.5,1.,'both',n=80,degree=8,graphs=1,draws=1)]
    def export(self):return {'fixture':'two real cascades'}
    def execution_count(self,*args):return 2

class RunnerChecks(unittest.TestCase):
    def test_repeated_resume_retains_full_provenance_and_results(self):
        with workspace_temp() as folder,patch('runner.Design',SmallDesign):
            path=Path(folder)
            a=runner.run(path,'pilot',1,1)
            provenance=(path/'graph_provenance.json').read_bytes()
            scientific=(path/'results.jsonl').read_bytes()
            self.assertTrue(json.loads(provenance)['graphs'])
            for _ in range(2):
                b=runner.run(path,'pilot',1,1,resume=True)
                self.assertEqual(b['scientific_results_sha256'],a['scientific_results_sha256'])
                self.assertEqual(b['new_execution_counts'],{})
                self.assertEqual((path/'graph_provenance.json').read_bytes(),provenance)
                self.assertEqual((path/'results.jsonl').read_bytes(),scientific)
    def test_resume_rejects_configuration_or_code_change(self):
        with workspace_temp() as folder,patch('runner.Design',SmallDesign):
            path=Path(folder);runner.run(path,'pilot',1,1)
            with patch('runner.source_hashes',lambda:{'model.py':'changed'}):
                with self.assertRaises(ValueError):runner.run(path,'pilot',1,1,resume=True)
    def test_main_cannot_silently_run_a_truncated_design(self):
        with workspace_temp() as folder,patch('runner.Design',SmallDesign):
            with self.assertRaises(ValueError):runner.run(folder,'main',1,1)

if __name__=='__main__':unittest.main(verbosity=2)
