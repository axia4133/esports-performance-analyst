"""MCP standard stdio transport; same read-only tools as HTTP application."""
import os
from functools import lru_cache
from mcp.server.fastmcp import FastMCP
from . import data
from .model import WinModel
from .agent import Analyst
server=FastMCP('RiftInsight')
@lru_cache(maxsize=1)
def analyst():
    path=data.db_path()
    data.init_db(path)
    return Analyst(path,WinModel(path))
@server.tool()
def player_profile(player:str)->dict:
    """Aggregate history by exact player name or stable player ID."""
    return analyst().call('profile',player)
@server.tool()
def compare_outcomes(player:str)->dict:
    """Compare winning and losing game snapshots."""
    return analyst().call('compare',player)
@server.tool()
def predict_latest(player:str)->dict:
    """Estimate the selected player’s team win probability using minute-15 team features."""
    return analyst().call('predict',player)
@server.tool()
def retrieve_guidance(question:str)->dict:
    """Search authored coaching guidance."""
    return analyst().call('retrieve','',question)
if __name__=='__main__':
    server.run(transport='stdio')
