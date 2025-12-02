import argparse
import datetime


def parse_args():
    """Parse command line arguments and return as Namespace."""
    parser = argparse.ArgumentParser(description="Graph-based Fraud Detection")
    
    # Directories
    parser.add_argument('--training-dir', type=str, default='./data',
                        help='Directory containing training data')
    
    dt = datetime.datetime.now().strftime('%Y_%m_%d_%H_%M_%S')
    parser.add_argument('--model-dir', type=str, default=f'./model/{dt}',
                        help='Directory to save trained model')
    
    parser.add_argument('--output-dir', type=str, default='./output',
                        help='Directory for output files')
    
    # Data files
    parser.add_argument('--nodes', type=str, default='features.csv',
                        help='Node features file')
    
    parser.add_argument('--target-ntype', type=str, default='TransactionID',
                        help='Target node type for prediction')
    
    parser.add_argument('--edges', type=str, default='relation*',
                        help='Edge list file pattern')
    
    parser.add_argument('--labels', type=str, default='tags.csv',
                        help='Labels file')
    
    parser.add_argument('--new-accounts', type=str, default='test.csv',
                        help='Test accounts file')
    
    # Training parameters
    parser.add_argument('--compute-metrics', 
                        type=lambda x: str(x).lower() in ['true', '1', 'yes'], 
                        default=True,
                        help='Whether to compute metrics during training')
    
    parser.add_argument('--threshold', type=float, default=0,
                        help='Classification threshold')
    
    parser.add_argument('--num-gpus', type=int, default=0,
                        help='Number of GPUs to use')
    
    parser.add_argument('--optimizer', type=str, default='adam',
                        help='Optimizer type')
    
    parser.add_argument('--lr', type=float, default=1e-2,
                        help='Learning rate')
    
    parser.add_argument('--n-epochs', type=int, default=20,
                        help='Number of training epochs')
    
    # Model architecture
    parser.add_argument('--n-hidden', type=int, default=32,
                        help='Hidden layer size')
    
    parser.add_argument('--n-layers', type=int, default=2,
                        help='Number of GNN layers')
    
    parser.add_argument('--weight-decay', type=float, default=5e-4,
                        help='Weight decay (L2 regularization)')
    
    parser.add_argument('--dropout', type=float, default=0.2,
                        help='Dropout rate')
    
    parser.add_argument('--embedding-size', type=int, default=360,
                        help='Embedding size for non-target node types')
    
    args = parser.parse_known_args()[0]
    
    return args