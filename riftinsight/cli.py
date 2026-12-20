import argparse,json
from . import data
from .model import WinModel
from .agent import Analyst
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--db',default='artifacts/matches.sqlite')
    p.add_argument('--csv')
    p.add_argument('--ask')
    p.add_argument('--player',default='Aster')
    args=p.parse_args()
    data.init_db(args.db,args.csv)
    a=Analyst(args.db,WinModel(args.db))
    print(json.dumps(a.offline(args.player,args.ask).model_dump() if args.ask else {'source':data.source_name(args.db),**a.model.metrics},indent=2))
if __name__=='__main__': main()
