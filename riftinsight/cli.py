import argparse,json
from . import data
from .model import WinModel
from .agent import Analyst
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--db',default=data.db_path())
    p.add_argument('--csv')
    p.add_argument('--ask')
    p.add_argument('--player',help='Player name or stable Oracle’s Elixir player ID')
    args=p.parse_args()
    data.init_db(args.db,args.csv)
    a=Analyst(args.db,WinModel(args.db))
    print(json.dumps(a.offline(args.player or data.players(args.db)[0]['player_id'],args.ask).model_dump() if args.ask else {'source':data.source_name(args.db),'import_report':data.import_report(args.db),**a.model.metrics},indent=2))
if __name__=='__main__': main()
