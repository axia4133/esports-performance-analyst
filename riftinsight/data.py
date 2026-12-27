"""Version 2: Oracle's Elixir ingestion, game and participant storage, read-only analytics."""
import csv
import hashlib
import json
import math
import random
import sqlite3
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path
import os

FEATURES = ('team_gold_diff15', 'team_xp_diff15', 'team_cs_diff15', 'team_kill_diff15')
PLAYER_FEATURES = ('gold_diff15', 'xp_diff15', 'cs_diff15')
COMPARISON_FEATURES = (*PLAYER_FEATURES, *FEATURES)
PLAYERS = ('Aster','Briar','Cinder','Drift','Echo','Flux','Glint','Halo')
ROLES = {'top':'TOP','jng':'JUNGLE','mid':'MID','bot':'ADC','sup':'SUPPORT'}
SOURCE = "Oracle's Elixir historical esports"
DEFAULT_DB = 'artifacts/riftinsight.sqlite'
REQUIRED = ('gameid','league','date','datacompleteness','participantid','side','position',
            'playername','playerid','teamname','result','golddiffat15','xpdiffat15',
            'csdiffat15','killsat15')

def db_path():
    return os.getenv('RIFT_DB', DEFAULT_DB)

@contextmanager
def connect(path):
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.execute('PRAGMA foreign_keys=ON')
    try:
        with db:
            yield db
    finally:
        db.close()

def generate(seed=42, days=300):
    """Synthetic fixtures: one tracked participant per simulated game; no real telemetry."""
    rng = random.Random(seed)
    for day in range(days):
        for i, name in enumerate(PLAYERS):
            strength = (i-3.5)*.15 + .15*math.sin(day/28)
            gold = round(rng.gauss(strength*850,1850))
            xp = round(gold*.32+rng.gauss(0,750))
            cs = round(gold/160+rng.gauss(0,12))
            kills = round(gold/650+rng.gauss(0,3))
            z = .00052*gold+.0003*xp+.012*cs+.13*kills+strength
            win = int(rng.random()<1/(1+math.exp(-z)))
            side = 'Blue' if (i+day)%2==0 else 'Red'
            sign = 1 if side=='Blue' else -1
            gid=f'demo-{day:03d}-{i}'
            played=(date(2025,1,1)+timedelta(days=day)).isoformat()
            game=(gid,played,played+'T00:00:00','DEMO',f'Synthetic {name}',f'Synthetic opponent',
                  sign*gold,sign*xp,sign*cs,sign*kills,win if sign==1 else 1-win)
            if side=='Red':
                game=(*game[:4],game[5],game[4],*game[6:])
            participant=(gid,1 if sign==1 else 6,f'demo:{name}',name,
                         f'Synthetic {name}',side,list(ROLES.values())[i%5],
                         round(gold/5),round(xp/5),round(cs/5))
            yield game,participant

def _integer(value):
    # OE CSV numbers are integer counts; reject fractional/nonfinite/absurd values.
    v=float(value)
    if not math.isfinite(v) or not v.is_integer() or abs(v)>100000:
        raise ValueError('invalid numeric value')
    return int(v)

def _report(games,participants,**kwargs):
    return {**kwargs,'games':len(games),'player_observations':len(participants),
            'players':len({p[2] for p in participants}),
            'date_start':min(g[1] for g in games),'date_end':max(g[1] for g in games),
            'distinct_dates':len({g[1] for g in games}),
            'games_by_league':dict(sorted(Counter(g[3] for g in games).items()))}

def read_oracle_csv(path):
    """Audit entire games, retain valid team snapshots; skip unidentified player rows.
    Never use post-minute-15 columns other than the supervised target.
    """
    groups=defaultdict(list)
    input_rows=0
    with open(path,newline='',encoding='utf-8-sig') as f:
        reader=csv.DictReader(f)
        if reader.fieldnames is None or not set(REQUIRED)<=set(reader.fieldnames):
            raise ValueError('Not an Oracle’s Elixir match CSV. Missing columns: '+
                             ', '.join(sorted(set(REQUIRED)-set(reader.fieldnames or []))))
        for line,r in enumerate(reader,2):
            input_rows+=1
            if any(r[k] is None for k in REQUIRED):
                raise ValueError(f'Malformed CSV row {line}')
            key=(r['league'].strip(),r['gameid'].strip())
            if not all(key):
                raise ValueError(f'Missing league or game ID at row {line}')
            groups[key].append({k:r[k].strip() for k in REQUIRED})
    games=[]; participants=[]; excluded=Counter(); excluded_by_league=Counter()
    skipped_players=Counter()
    for (league,raw_id),rows in groups.items():
        def reject(reason):
            excluded[reason]+=1
            excluded_by_league[league]+=1
        if any(r['datacompleteness']!='complete' for r in rows):
            reject('incomplete_telemetry'); continue
        if len(rows)!=12 or len({r['participantid'] for r in rows})!=12:
            reject('invalid_game_structure'); continue
        teams={r['side']:r for r in rows if r['position']=='team'}
        people=[r for r in rows if r['position']!='team']
        if (set(teams)!= {'Blue','Red'} or len(people)!=10 or
            any({r['position'] for r in people if r['side']==s}!=set(ROLES)
                for s in ('Blue','Red'))):
            reject('invalid_game_structure'); continue
        b,r=teams['Blue'],teams['Red']
        try:
            played_at=datetime.fromisoformat(b['date']).isoformat()
            played=datetime.fromisoformat(b['date']).date().isoformat()
            if any(datetime.fromisoformat(x['date']).date().isoformat()!=played for x in rows):
                raise ValueError('inconsistent dates')
            if set(x['result'] for x in teams.values())!={'0','1'}:
                raise ValueError('invalid game result')
            if any(x['result']!=teams[x['side']]['result'] for x in people):
                raise ValueError('inconsistent participant result')
        except (ValueError,KeyError):
            reject('invalid_dates_or_outcomes'); continue
        try:
            blue=tuple(_integer(b[k]) for k in ('golddiffat15','xpdiffat15','csdiffat15'))
            red=tuple(_integer(r[k]) for k in ('golddiffat15','xpdiffat15','csdiffat15'))
            if blue!=tuple(-v for v in red):
                raise ValueError('asymmetric team differential')
            bk,rk=_integer(b['killsat15']),_integer(r['killsat15'])
            if min(bk,rk)<0:
                raise ValueError('negative kills')
        except (ValueError,TypeError,OverflowError):
            reject('invalid_minute15_team_features'); continue
        gid=f'{league}:{raw_id}'
        games.append((gid,played,played_at,league,b['teamname'],r['teamname'],*blue,bk-rk,int(b['result'])))
        seen=set()
        for x in people:
            if not x['playerid'] or not x['playername']:
                skipped_players['missing_player_identity']+=1; continue
            if x['playerid'] in seen:
                skipped_players['duplicate_player_identity']+=1; continue
            try:
                pid=_integer(x['participantid'])
                if not 1<=pid<=10 or (pid<=5)!=(x['side']=='Blue'):
                    raise ValueError('invalid participant')
                values=tuple(_integer(x[k]) for k in ('golddiffat15','xpdiffat15','csdiffat15'))
            except (ValueError,TypeError,OverflowError):
                skipped_players['invalid_minute15_player_features']+=1; continue
            seen.add(x['playerid'])
            participants.append((gid,pid,x['playerid'],x['playername'],x['teamname'],
                                 x['side'],ROLES[x['position']],*values))
    _validate_training(games,participants)
    with open(path,'rb') as f:
        sha=hashlib.file_digest(f,'sha256').hexdigest()
    report=_report(games,participants,input_rows=input_rows,input_games=len(groups),
                   excluded_games=dict(excluded),excluded_games_by_league=dict(excluded_by_league),
                   skipped_player_rows=dict(skipped_players),source_file=Path(path).name,sha256=sha)
    return games,participants,report

def _validate_training(games,participants):
    dates=sorted({g[1] for g in games})
    if len(games)<100 or len(dates)<10 or not participants:
        raise ValueError('Require >=100 valid games, >=10 dates, and identifiable players')
    a,b=dates[int(len(dates)*.6)],dates[int(len(dates)*.8)]
    labels=[set(),set(),set()]
    for g in games:
        labels[0 if g[1]<a else 1 if g[1]<b else 2].add(g[-1])
    if any(s!={0,1} for s in labels):
        raise ValueError('Every chronological split must contain both game outcomes')

def init_db(path, source=None):
    path=Path(path)
    # Validate full import before touching the existing database.
    incoming=read_oracle_csv(source) if source is not None else None
    path.parent.mkdir(parents=True,exist_ok=True)
    with connect(path) as db:
        old=db.execute("SELECT type FROM sqlite_master WHERE name='matches'").fetchone()
        if old and old[0]=='table':
            raise ValueError('Legacy V1 database. Use the new default artifacts/riftinsight.sqlite or a fresh --db path.')
        db.execute('CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
        db.execute('''CREATE TABLE IF NOT EXISTS games (
          match_id TEXT PRIMARY KEY NOT NULL, played_on TEXT NOT NULL, played_at TEXT NOT NULL, league TEXT NOT NULL,
          blue_team TEXT NOT NULL, red_team TEXT NOT NULL,
          team_gold_diff15 INTEGER NOT NULL, team_xp_diff15 INTEGER NOT NULL,
          team_cs_diff15 INTEGER NOT NULL, team_kill_diff15 INTEGER NOT NULL,
          blue_win INTEGER NOT NULL CHECK(blue_win IN (0,1)))''')
        db.execute('''CREATE TABLE IF NOT EXISTS participants (
          match_id TEXT NOT NULL REFERENCES games(match_id) ON DELETE CASCADE,
          participant_id INTEGER NOT NULL, player_id TEXT NOT NULL, player_name TEXT NOT NULL,
          team_name TEXT NOT NULL, side TEXT NOT NULL CHECK(side IN ('Blue','Red')),
          role TEXT NOT NULL CHECK(role IN ('TOP','JUNGLE','MID','ADC','SUPPORT')),
          gold_diff15 INTEGER NOT NULL, xp_diff15 INTEGER NOT NULL, cs_diff15 INTEGER NOT NULL,
          PRIMARY KEY(match_id,participant_id), UNIQUE(match_id,player_id))''')
        db.execute('CREATE INDEX IF NOT EXISTS player_lookup ON participants(player_id,match_id)')
        db.execute('CREATE INDEX IF NOT EXISTS player_name_lookup ON participants(player_name)')
        db.execute('CREATE INDEX IF NOT EXISTS match_date ON games(played_on)')
        db.execute('''CREATE VIEW IF NOT EXISTS matches AS
          SELECT p.match_id,p.participant_id,p.player_id,p.player_name AS player,p.team_name,p.side,p.role,
          g.played_on,g.played_at,g.league,p.gold_diff15,p.xp_diff15,p.cs_diff15,
          CASE WHEN p.side='Blue' THEN g.team_gold_diff15 ELSE -g.team_gold_diff15 END AS team_gold_diff15,
          CASE WHEN p.side='Blue' THEN g.team_xp_diff15 ELSE -g.team_xp_diff15 END AS team_xp_diff15,
          CASE WHEN p.side='Blue' THEN g.team_cs_diff15 ELSE -g.team_cs_diff15 END AS team_cs_diff15,
          CASE WHEN p.side='Blue' THEN g.team_kill_diff15 ELSE -g.team_kill_diff15 END AS team_kill_diff15,
          CASE WHEN p.side='Blue' THEN g.blue_win ELSE 1-g.blue_win END AS win
          FROM participants p JOIN games g ON p.match_id=g.match_id''')
        if incoming is None and db.execute('SELECT count(*) FROM games').fetchone()[0]:
            return
        if incoming is None:
            records=list(generate())
            games,participants=map(list,zip(*records))
            _validate_training(games,participants)
            report=_report(games,participants,input_games=len(games),excluded_games={},
                           skipped_player_rows={},source_file=None)
            source_label='synthetic demo'
        else:
            games,participants,report=incoming
            source_label=SOURCE
        db.execute('DELETE FROM participants')
        db.execute('DELETE FROM games')
        db.executemany('INSERT INTO games VALUES (?,?,?,?,?,?,?,?,?,?,?)',games)
        db.executemany('INSERT INTO participants VALUES (?,?,?,?,?,?,?,?,?,?)',participants)
        db.executemany('INSERT OR REPLACE INTO metadata VALUES (?,?)',
                       [('source',source_label),('import_report',json.dumps(report)),('schema_version','2')])

def source_name(path):
    with connect(path) as db:
        return db.execute("SELECT value FROM metadata WHERE key='source'").fetchone()[0]

def import_report(path):
    with connect(path) as db:
        return json.loads(db.execute("SELECT value FROM metadata WHERE key='import_report'").fetchone()[0])

def players(path):
    """Stable IDs and most recent display name/team. Default to most observed player."""
    with connect(path) as db:
        return [dict(r) for r in db.execute('''WITH ranked AS (
          SELECT player_id,player,team_name, count(*) OVER(PARTITION BY player_id) AS matches,
          row_number() OVER(PARTITION BY player_id ORDER BY played_at DESC, match_id DESC) AS rn
          FROM matches)
          SELECT player_id,player,team_name,matches FROM ranked WHERE rn=1
          ORDER BY matches DESC,player COLLATE NOCASE,player_id''')]

def _resolve(db,player):
    row=db.execute('SELECT player_id FROM participants WHERE player_id=? LIMIT 1',(player,)).fetchone()
    if row: return row[0]
    ids=db.execute('SELECT DISTINCT player_id FROM participants WHERE player_name=? COLLATE NOCASE',(player,)).fetchall()
    if len(ids)!=1: raise ValueError('Unknown or ambiguous player; select a unique player ID')
    return ids[0][0]

def resolve_player(path,player):
    with connect(path) as db:
        return _resolve(db,player)

def profile(path,player):
    with connect(path) as db:
        pid=_resolve(db,player)
        result=dict(db.execute('''SELECT count(*) AS matches,avg(win) AS win_rate,
          avg(gold_diff15) AS avg_gold_diff15,avg(cs_diff15) AS avg_cs_diff15
          FROM matches WHERE player_id=?''',(pid,)).fetchone())
        result.update(dict(db.execute('''SELECT player,player_id,team_name,role FROM matches
          WHERE player_id=? ORDER BY played_at DESC,match_id DESC LIMIT 1''',(pid,)).fetchone()))
        return result

def comparison(path,player):
    with connect(path) as db:
        pid=_resolve(db,player)
        cols=','.join(f'avg({k}) AS {k}' for k in COMPARISON_FEATURES)
        return [dict(r) for r in db.execute(f'''SELECT win,count(*) AS n,{cols}
             FROM matches WHERE player_id=? GROUP BY win ORDER BY win DESC''',(pid,))]

def recent(path,player,limit=30):
    with connect(path) as db:
        pid=_resolve(db,player)
        return [dict(r) for r in db.execute('SELECT * FROM matches WHERE player_id=? ORDER BY played_at DESC,match_id DESC LIMIT ?',(pid,limit))]
