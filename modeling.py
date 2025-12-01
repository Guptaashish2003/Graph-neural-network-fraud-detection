# ============================================================
#   GRAPH-BASED FRAUD DETECTION MODELING SCRIPT
# ============================================================

import os
os.environ["DGLBACKEND"] = "pytorch"

import torch as th
import numpy as np
import dgl

from train import train_fg, initial_record
from gnn.graph_utils import get_edgelists, construct_graph
from gnn.data import get_labels
from gnn.args import parse_args
from gnn.utils import save_model
from gnn.pytorch_model import get_model


print("All imports loaded successfully.\n")

# ---------------------------------------------------------
# 1. LOAD ARGUMENTS
# ---------------------------------------------------------

args = parse_args()
print("Arguments Loaded:")
print(args)
print("-" * 60)

training_dir = args.training_dir

# ---------------------------------------------------------
# 2. LOAD EDGE LIST FILES
# ---------------------------------------------------------

print("Loading edge list files...")
edge_files = get_edgelists(args.edges, training_dir)
print(f"Found {len(edge_files)} edge files.")

# ---------------------------------------------------------
# 3. CONSTRUCT GRAPH + NODE FEATURES
# ---------------------------------------------------------

print("\nConstructing heterogeneous graph...")

g, features, target_map, id_map = construct_graph(
    training_dir,
    edge_files,
    args.nodes,
    args.target_ntype
)

print(f"Graph constructed successfully!")
print("Node types:", g.ntypes)
print("Edge types:", g.etypes)

# Normalize features
features = th.tensor(features).float()
mean = features.mean(0)
std = features.std(0) + 1e-6
features = (features - mean) / std

g.nodes[args.target_ntype].data["features"] = features

# ---------------------------------------------------------
# 4. LOAD LABELS FOR TARGET NODES
# ---------------------------------------------------------

print("\nLoading labels and masks...")

n_target_nodes = g.number_of_nodes(args.target_ntype)

labels, _, test_mask = get_labels(
    target_map,
    n_target_nodes,
    args.target_ntype,
    os.path.join(training_dir, args.labels),
    os.path.join(training_dir, args.new_accounts)
)

labels = th.tensor(labels).long()
test_mask = th.tensor(test_mask).float()

print("Labels loaded.")
print(f"Total target nodes     : {n_target_nodes}")
print(f"Masked (test) nodes    : {int(test_mask.sum().item())}")
print("-" * 60)

# ---------------------------------------------------------
# 5. INITIALIZE MODEL
# ---------------------------------------------------------

device = th.device("cuda" if args.num_gpus > 0 else "cpu")

ntype_dict = {nt: g.number_of_nodes(nt) for nt in g.ntypes}
in_feats = features.shape[1]

print("\nInitializing model...")
model = get_model(ntype_dict, g.etypes, vars(args), in_feats, 2, device)

optimizer = th.optim.Adam(
    model.parameters(),
    lr=args.lr,
    weight_decay=args.weight_decay
)

loss_fn = th.nn.CrossEntropyLoss()

print("Model initialized.\n")
print(model)
print("-" * 60)

# ---------------------------------------------------------
# 6. TRAINING
# ---------------------------------------------------------

print("\nStarting training...\n")
initial_record()

model, preds, probas = train_fg(
    model=model,
    optimizer=optimizer,
    loss_fn=loss_fn,
    features=features,
    labels=labels,
    g_train=g,
    g_test=g,
    test_mask=test_mask,
    device=device,
    epochs=args.n_epochs,
    threshold=args.threshold,
    compute_metrics=args.compute_metrics,
    output_dir=args.output_dir
)

print("\nTraining completed.")
print("-" * 60)

# ---------------------------------------------------------
# 7. SAVE MODEL + NORMALIZATION PARAMS + ID MAP
# ---------------------------------------------------------

print("Saving trained model...")

save_model(
    g=g,
    model=model,
    path=args.model_dir,
    id_map=id_map,
    mean=mean,
    std=std
)

print(f"Model saved to: {args.model_dir}")
print("All done.")
