import argparse
import datetime

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--training-dir', type=str, default='./data')
    dt = datetime.datetime.now().strftime('%Y_%m_%d_%H_%M_%S')
    parser.add_argument('--model-dir', type=str, default='./model/'+dt)
    parser.add_argument('--output-dir', type=str, default='./output')
    parser.add_argument('--nodes', type=str, default='features.csv')
    parser.add_argument('--target-ntype', type=str, default='TransactionID')
    parser.add_argument('--edges', type=str, default='relation*')
    parser.add_argument('--labels', type=str, default='tags.csv')
    parser.add_argument('--new-accounts', type=str, default='test.csv')
    parser.add_argument('--compute-metrics', type=lambda x: str(x).lower() in ['true', '1', 'yes'], default=True)
    parser.add_argument('--threshold', type=float, default=0)
    parser.add_argument('--num-gpus', type=int, default=0)
    parser.add_argument('--optimizer', type=str, default='adam')
    parser.add_argument('--lr', type=float, default=1e-2)
    parser.add_argument('--n-epochs', type=int, default=20)
    parser.add_argument('--n-hidden', type=int, default=32)
    parser.add_argument('--n-layers', type=int, default=2)
    parser.add_argument('--weight-decay', type=float, default=5e-4)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--embedding-size', type=int, default=360)

    return parser.parse_known_args()[0]
