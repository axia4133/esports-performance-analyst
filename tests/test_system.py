import csv,json,tempfile,unittest
from datetime import date,timedelta
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
from riftinsight import data
from riftinsight.model import WinModel
from riftinsight.agent import Analyst
from riftinsight.knowledge import Knowledge

def oracle_fixture(path, bad=False):
    """Tiny invented OE-format fixtures, not copied from the actual dataset."""
    fields=[*data.REQUIRED,'towers','dragons','golddiffat20']
    with open(path,'w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        for day in range(20):
            for n in range(6):
                gid=f'g{day}-{n}'
                blue_win=(day+n)%2
                diff=500 if blue_win else -500
                for side,sign in [('Blue',1),('Red',-1)]:
                    for j,pos in enumerate([*data.ROLES,'team']):
                        pid=(j+1 if sign==1 else j+6) if pos!='team' else (100 if sign==1 else 200)
                        r=dict(gameid=gid,league='TEST',date=(date(2026,1,1)+timedelta(days=day)).isoformat()+' 12:00:00',
                               datacompleteness='complete',participantid=pid,side=side,position=pos,
                               playername=f'Player{pid}' if pos!='team' else '',
                               playerid=f'id{pid}' if pos!='team' else '',teamname=side,
                               result=blue_win if sign==1 else 1-blue_win,
                               golddiffat15=sign*diff if pos=='team' else sign*diff//5,
                               xpdiffat15=sign*diff//2 if pos=='team' else sign*diff//10,
                               csdiffat15=sign*10 if pos=='team' else sign*2,
                               killsat15=4 if side=='Blue' else 2,
                               towers=999,dragons=999,golddiffat20=99999)
                        if bad and day==0 and n==0:r['datacompleteness']='partial'
                        if bad and day==0 and n==1 and pid==1:r['playerid']=''
                        if bad and day==0 and n==2 and pos=='team':r['golddiffat15']=''
                        writer.writerow(r)

class SystemTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.path=Path(cls.tmp.name)/'test.sqlite'
        data.init_db(cls.path)
        cls.model=WinModel(cls.path)
        cls.a=Analyst(cls.path,cls.model)
        cls.csv=Path(cls.tmp.name)/'oe_fixture.csv'
        oracle_fixture(cls.csv,True)
        cls.real=Path(cls.tmp.name)/'import.sqlite'
        data.init_db(cls.real,cls.csv)
        cls.real_model=WinModel(cls.real)
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def test_reproducibility(self):
        self.assertEqual(list(data.generate()),list(data.generate()))
        self.assertEqual(len(list(data.generate())),2400)
    def test_profile_counts(self):
        p=data.profile(self.path,'Aster')
        self.assertEqual(p['matches'],300)
        rows=data.recent(self.path,'Aster',300)
        self.assertAlmostEqual(p['win_rate'],sum(r['win'] for r in rows)/len(rows))
    def test_sql_injection(self):
        with self.assertRaises(ValueError): data.profile(self.path,"Aster' OR 1=1 --")
    def test_group_means(self):
        rows=[r for r in data.recent(self.path,'Aster',300) if r['win']==1]
        group=data.comparison(self.path,'Aster')[0]
        self.assertEqual(group['n'],len(rows))
        self.assertAlmostEqual(group['gold_diff15'],sum(r['gold_diff15'] for r in rows)/len(rows))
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
        snapshot['gold_diff15']=99999
        snapshot['towers']=999
        self.assertEqual(p,self.model.predict(snapshot))
        self.assertTrue(0<=p<=1)
    def test_retrieval(self):
        for q,expected in [('vision ward safely','vision'),('farming missed last hits','farm'),('objective preparation','objectives'),('small sample size uncertainty','sample'),('win probability model','prediction')]:
            with self.subTest(q=q):self.assertEqual(Knowledge().search(q)[0]['id'],expected)
    def test_unrelated(self):self.assertEqual(Knowledge().search('quasar astrophysics'),[])
    def test_routes(self):
        for q,tool in [('Compare wins and losses','compare'),('What is the win probability?','predict'),('Give me my profile','profile')]:
            ans=self.a.offline('Aster',q)
            self.assertIn(tool,ans.tool_trace)
            self.assertIn(tool,ans.citations)
    def test_invalid_csv_preserves_db(self):
        f=Path(self.tmp.name)/'invalid.csv'
        f.write_text('gameid,player\nabc,Aster\n')
        with self.assertRaisesRegex(ValueError,'Missing columns'):data.init_db(self.real,f)
        self.assertEqual(data.import_report(self.real)['games'],118)
    def test_oracle_audit_and_schema(self):
        report=data.import_report(self.real)
        self.assertEqual(report['input_games'],120)
        self.assertEqual(report['games'],118)
        self.assertEqual(report['player_observations'],1179)
        self.assertEqual(report['excluded_games'],{'incomplete_telemetry':1,'invalid_minute15_team_features':1})
        self.assertEqual(report['skipped_player_rows'],{'missing_player_identity':1})
        with data.connect(self.real) as db:
            self.assertEqual(db.execute('SELECT count(*) FROM games').fetchone()[0],118)
            self.assertEqual(db.execute('SELECT count(*) FROM participants').fetchone()[0],1179)
            self.assertEqual(db.execute('SELECT count(DISTINCT match_id) FROM games').fetchone()[0],118)
        self.assertEqual(data.source_name(self.real),data.SOURCE)
        self.assertEqual(sum(self.real_model.metrics['split'][x] for x in ('train','validation','test')),118)
    def test_same_team_and_opposite_probabilities(self):
        blue=data.recent(self.real,'id1',1)[0]
        teammate=data.recent(self.real,'id2',1)[0]
        red=data.recent(self.real,'id6',1)[0]
        self.assertEqual(blue['match_id'],red['match_id'])
        self.assertEqual(blue['team_kill_diff15'],2)
        self.assertEqual(red['team_kill_diff15'],-2)
        self.assertEqual(self.real_model.predict(blue),self.real_model.predict(teammate))
        self.assertAlmostEqual(self.real_model.predict(blue)+self.real_model.predict(red),1)
        self.assertEqual(blue['gold_diff15'],blue['team_gold_diff15']/5)
    def test_all_games_in_one_date_split(self):
        m=self.real_model.metrics['split']
        with data.connect(self.real) as db:
            n=db.execute('SELECT count(*) FROM games WHERE played_on>=?',(m['test_start'],)).fetchone()[0]
            self.assertEqual(n,m['test'])
    def test_player_lookup(self):
        self.assertEqual(data.resolve_player(self.real,'Player1'),'id1')
        self.assertEqual(data.profile(self.real,'id1')['matches'],117)
        self.assertEqual(data.profile(self.real,'Player2')['matches'],118)
        self.assertEqual(len(data.players(self.real)),10)
    def test_llm_mock(self):
        class Fake:
            def __init__(self):self.i=0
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
        with patch.object(app,'DB',str(self.real)),TestClient(app.app) as c:
            self.assertEqual(c.get('/').status_code,200)
            self.assertEqual(c.get('/app.js').status_code,200)
            o=c.get('/api/overview?player=id1').json()
            self.assertEqual(o['source'],data.SOURCE)
            self.assertEqual(o['profile']['player_id'],'id1')
            self.assertEqual(o['import_report']['games'],118)
            self.assertIn('team_gold_diff15',o['prediction']['features'])
            self.assertNotIn('objective_diff15',o['prediction']['features'])
            self.assertEqual(c.get('/api/overview?player=unknown').status_code,404)
            self.assertEqual(c.post('/api/ask',json={'player':'id1','question':'my profile'}).json()['mode'],'local')
            self.assertEqual(c.post('/api/ask',json={'player':'id1','question':'x','mode':'bad'}).status_code,400)

if __name__=='__main__':unittest.main()
