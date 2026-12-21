"""Reproducible synthetic match snapshots and parameterized SQLite analytics."""
import csv
import math
import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path
from contextlib import contextmanager

FEATURES = ('gold_diff15', 'xp_diff15', 'cs_diff15', 'team_kill_diff15', 'objective_diff15')
FIELDS = ('match_id','player','played_on','role',*FEATURES,'win')
PLAYERS = ('Aster','Briar','Cinder','Drift','Echo','Flux','Glint','Halo')
ROLES = ('TOP','JUNGLE','MID','ADC','SUPPORT')

def generate(seed=42, days=300):
    rng = random.Random(seed)
    for day in range(days):
        for i, player in enumerate(PLAYERS):
            strength = (i-3.5)*0.15 + 0.15*math.sin(day/28)
            gold = round(rng.gauss(strength*850, 1850))
            xp = round(gold * .32 + rng.gauss(0, 750))
            cs = round(gold/160 + rng.gauss(0, 12))
            kills = round(gold/650 + rng.gauss(0, 3))
            objectives = max(-4,min(4,round(gold/2400+rng.gauss(0,1.2))))
            logit = .00052*gold+.0003*xp+.012*cs+.13*kills+.33*objectives+strength
            win = int(rng.random() < 1/(1+math.exp(-logit)))
            yield (f'm{day:03d}-{i}',player,(date(2025,1,1)+timedelta(days=day)).isoformat(),
                   ROLES[i%5],gold,xp,cs,kills,objectives,win)

@contextmanager
def connect(path):
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    try:
        with db:
            yield db
    finally:
        db.close()

def init_db(path, source=None):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with connect(path) as db:
        db.execute('CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
        db.execute('''CREATE TABLE IF NOT EXISTS matches (
          match_id TEXT PRIMARY KEY, player TEXT NOT NULL, played_on TEXT NOT NULL, role TEXT NOT NULL,
          gold_diff15 INTEGER NOT NULL, xp_diff15 INTEGER NOT NULL, cs_diff15 INTEGER NOT NULL,
          team_kill_diff15 INTEGER NOT NULL, objective_diff15 INTEGER NOT NULL, win INTEGER NOT NULL CHECK(win IN (0,1)))''')
        db.execute('CREATE INDEX IF NOT EXISTS player_date ON matches(player,played_on)')
        if source is None and db.execute('SELECT count(*) FROM matches').fetchone()[0]:
            return
        rows = list(generate()) if source is None else read_csv(source)
        if len(rows) < 100: raise ValueError('At least 100 snapshots required')
        if len({x[2] for x in rows}) < 10: raise ValueError('At least ten distinct dates required')
        db.execute('DELETE FROM matches')
        db.executemany('INSERT INTO matches VALUES (?,?,?,?,?,?,?,?,?,?)',rows)
        db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)',('source','synthetic demo' if source is None else 'user-imported CSV'))

def read_csv(path):
    rows=[]
    seen=set()
    with open(path,newline='',encoding='utf-8-sig') as f:
        reader=csv.DictReader(f)
        if reader.fieldnames is None or not set(FIELDS).issubset(reader.fieldnames):
            raise ValueError('Missing required fields: '+', '.join(FIELDS))
        for n,r in enumerate(reader,2):
            try:
                identifier,player,day,role = (r[k].strip() for k in FIELDS[:4])
                vals=[int(r[k]) for k in (*FEATURES,'win')]
                if not identifier or not player or identifier in seen or role not in ROLES or vals[-1] not in (0,1):
                    raise ValueError('invalid identity, duplicate, role, or target')
                if date.fromisoformat(day).isoformat()!=day: raise ValueError('expected ISO date')
                if any(abs(v)>100000 for v in vals[:-1]): raise ValueError('feature outside numeric bound')
                seen.add(identifier)
                rows.append((identifier,player,day,role,*vals))
            except (ValueError,TypeError,AttributeError) as e:
                raise ValueError(f'Invalid CSV row {n}: {e}') from e
    return rows

def source_name(path):
    with connect(path) as db:
        return db.execute("SELECT value FROM metadata WHERE key='source'").fetchone()[0]

def players(path):
    with connect(path) as db:
        return [r[0] for r in db.execute('SELECT DISTINCT player FROM matches ORDER BY player')]

def profile(path, player):
    with connect(path) as db:
        r = dict(db.execute('SELECT count(*) AS matches, avg(win) AS win_rate, avg(gold_diff15) AS avg_gold_diff15, avg(cs_diff15) AS avg_cs_diff15 FROM matches WHERE player=?',(player,)).fetchone())
        if not r['matches']: raise ValueError('Unknown player')
        return r

def comparison(path,player):
    with connect(path) as db:
        return [dict(r) for r in db.execute('''SELECT win, count(*) AS n, avg(gold_diff15) AS gold_diff15,
         avg(xp_diff15) AS xp_diff15, avg(cs_diff15) AS cs_diff15, avg(team_kill_diff15) AS team_kill_diff15,
         avg(objective_diff15) AS objective_diff15 FROM matches WHERE player=? GROUP BY win ORDER BY win DESC''',(player,))]

def recent(path,player,limit=30):
    with connect(path) as db:
        return [dict(r) for r in db.execute('SELECT * FROM matches WHERE player=? ORDER BY played_on DESC, match_id DESC LIMIT ?',(player,limit))]
