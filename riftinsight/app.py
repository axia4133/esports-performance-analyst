from contextlib import asynccontextmanager
import os
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel,Field
from . import data
from .model import WinModel
from .agent import Analyst,OpenAI
from .knowledge import Knowledge

DB=os.getenv('RIFT_DB','artifacts/matches.sqlite')
@asynccontextmanager
async def lifespan(app):
    data.init_db(DB)
    app.state.analyst=Analyst(DB,WinModel(DB))
    yield
app=FastAPI(title='RiftInsight',lifespan=lifespan)
class Question(BaseModel):
    player:str=Field(min_length=1,max_length=100)
    question:str=Field(min_length=1,max_length=500)
    mode:str='local'
@app.get('/api/overview')
def overview(player:str|None=None):
    a=app.state.analyst
    names=data.players(a.path)
    player=player or names[0]
    try:
        return {'player':player,'players':names,'source':data.source_name(a.path),'profile':data.profile(a.path,player),
          'comparison':data.comparison(a.path,player),'recent':data.recent(a.path,player),
          'prediction':a.call('predict',player),'metrics':a.model.metrics,'llm_enabled':bool(os.getenv('OPENAI_API_KEY'))}
    except ValueError as exc: raise HTTPException(404,str(exc))
@app.post('/api/ask')
def ask(q:Question):
    a=app.state.analyst
    if q.player not in data.players(a.path): raise HTTPException(404,'Unknown player')
    if q.mode=='local': return a.offline(q.player,q.question)
    if q.mode!='llm': raise HTTPException(400,'Unknown mode')
    try:
        client=OpenAI()
        # Dense retrieval only when explicitly invoking LLM mode with credentials.
        return Analyst(a.path,a.model,Knowledge(client.embed)).llm(q.player,q.question,client)
    except Exception:
        raise HTTPException(503,'LLM request unavailable or failed evidence validation. Try local mode.')
app.mount('/',StaticFiles(directory=Path(__file__).resolve().parent.parent/'static',html=True),name='static')
