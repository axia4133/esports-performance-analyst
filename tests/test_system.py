import csv,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
from riftinsight import data
from riftinsight.model import WinModel
from riftinsight.agent import Analyst
from riftinsight.knowledge import Knowledge

class SystemTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.path=Path(cls.tmp.name)/'test.sqlite'
        data.init_db(cls.path)
        cls.model=WinModel(cls.path)
        cls.a=Analyst(cls.path,cls.model)
    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()
    def test_reproducibility(self):
        self.assertEqual(list(data.generate()),list(data.generate()))
        self.assertEqual(len(list(data.generate())),2400)
    def test_profile_counts(self):
        rows=[r for r in data.generate() if r[1]=='Aster']
        p=data.profile(self.path,'Aster')
        self.assertEqual(p['matches'],len(rows))
        self.assertAlmostEqual(p['win_rate'],sum(r[-1] for r in rows)/len(rows))
    def test_sql_injection(self):
        with self.assertRaises(ValueError): data.profile(self.path,"Aster' OR 1=1 --")
    def test_group_means(self):
        rows=[r for r in data.generate() if r[1]=='Aster' and r[-1]==1]
        group=data.comparison(self.path,'Aster')[0]
        self.assertEqual(group['n'],len(rows))
        self.assertAlmostEqual(group['gold_diff15'],sum(r[4] for r in rows)/len(rows))
    def test_holdout(self):
        m=self.model.metrics
        self.assertEqual([m['split'][x] for x in ('train','validation','test')],[1440,480,480])
        self.assertEqual(m['baseline']['roc_auc'],.5)
        self.assertGreater(m['model']['roc_auc'],m['baseline']['roc_auc'])
        self.assertLess(m['model']['brier'],m['baseline']['brier'])
    def test_prediction_no_target(self):
        snapshot=data.recent(self.path,'Echo',1)[0]
        p=self.model.predict(snapshot)
        snapshot['win']=1-snapshot['win']
        self.assertEqual(p,self.model.predict(snapshot))
        self.assertTrue(0<=p<=1)
    def test_retrieval(self):
        for q,expected in [('vision ward safely','vision'),('farming missed last hits','farm'),('objective preparation','objectives'),('small sample size uncertainty','sample'),('win probability model','prediction')]:
            with self.subTest(q=q): self.assertEqual(Knowledge().search(q)[0]['id'],expected)
    def test_unrelated(self): self.assertEqual(Knowledge().search('quasar astrophysics'),[])
    def test_routes(self):
        for q,tool in [('Compare wins and losses','compare'),('What is the win probability?','predict'),('Give me my profile','profile')]:
            ans=self.a.offline('Aster',q)
            self.assertIn(tool,ans.tool_trace)
            self.assertIn(tool,ans.citations)
    def test_csv_reject_duplicate(self):
        f=Path(self.tmp.name)/'invalid.csv';row=next(data.generate())
        with f.open('w',newline='') as out:
            w=csv.writer(out);w.writerow(data.FIELDS);w.writerows([row,row])
        with self.assertRaisesRegex(ValueError,'duplicate'): data.read_csv(f)
    def test_llm_mock(self):
        class Fake:
            def __init__(self): self.i=0
            def chat(self,*args,**kwargs):
                self.i+=1
                if self.i==1:return {'tool_calls':[{'id':'one','type':'function','function':{'name':'profile','arguments':'{}'}}]}
                if self.i==2:return {'content':'done'}
                return {'content':json.dumps({'answer':'Based on the profile.','citations':['profile'],'suggestions':[]})}
        out=self.a.llm('Aster','my profile',Fake())
        self.assertEqual(out.mode,'llm');self.assertEqual(out.tool_trace,['profile'])
    def test_mcp_tools(self):
        from riftinsight import mcp_server
        with patch.object(mcp_server,'analyst',return_value=self.a):
            self.assertEqual(mcp_server.player_profile('Aster')['data']['matches'],300)
            self.assertEqual(mcp_server.compare_outcomes('Aster')['id'],'compare')
            self.assertIn('probability',mcp_server.predict_latest('Aster'))
            self.assertEqual(mcp_server.retrieve_guidance('vision ward')['data'][0]['id'],'vision')
    def test_http(self):
        from riftinsight import app
        with patch.object(app,'DB',str(self.path)), TestClient(app.app) as c:
            self.assertEqual(c.get('/').status_code,200)
            self.assertEqual(c.get('/api/overview').json()['source'],'synthetic demo')
            self.assertEqual(c.get('/api/overview?player=unknown').status_code,404)
            self.assertEqual(c.post('/api/ask',json={'player':'Aster','question':'my profile'}).json()['mode'],'local')
            self.assertEqual(c.post('/api/ask',json={'player':'Aster','question':'x','mode':'bad'}).status_code,400)

if __name__=='__main__': unittest.main()
