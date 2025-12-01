# %%
# ============================================================
#   GRAPH-BASED FRAUD DETECTION MODELING NOTEBOOK
# ============================================================

import os
os.environ["DGLBACKEND"] = "pytorch"

import torch as th
import dgl
import numpy as np
import glob

from train import train_fg, initial_record
from gnn.graph_utils import get_edgelists, construct_graph
from gnn.data import get_labels
from gnn.args import parse_args
from gnn.utils import save_model
from gnn.pytorch_model import get_model

print("All imports loaded successfully.")

# %%
# LOAD ARGUMENTS
args = parse_args()
print(args)

# %%
# LOAD EDGE LISTS
edge_files = get_edgelists(args.edges, args.training_dir)
print("Edge files loaded:", edge_files)

# BUILD GRAPH
g, features, target_id_to_node, id_to_node = construct_graph(
    args.training_dir,
    edge_files,
    args.nodes,
    args.target_ntype,
)

print("Graph built:", g)

# %%
# NORMALIZE FEATURES
features = th.tensor(features).float()
mean = features.mean(0)
std = features.std(0) + 1e-6
features = (features - mean) / std

g.nodes[args.target_ntype].data["features"] = features
print("Features normalized.")

# %%
# LOAD LABELS
n_target_nodes = g.number_of_nodes(args.target_ntype)

labels, _, test_mask = get_labels(
    target_id_to_node,
    n_target_nodes,
    args.target_ntype,
    os.path.join(args.training_dir, args.labels),
    os.path.join(args.training_dir, args.new_accounts),
)

labels = th.tensor(labels).long()
test_mask = th.tensor(test_mask).float()

print("Labels loaded. Test samples:", test_mask.sum().item())

# %%
# INITIALIZE MODEL
device = th.device("cuda:0" if args.num_gpus > 0 else "cpu")

ntype_dict = {nt: g.number_of_nodes(nt) for nt in g.ntypes}
in_feats = features.shape[1]
n_classes = 2

model = get_model(ntype_dict, g.etypes, vars(args), in_feats, n_classes, device)

optimizer = th.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
loss_fn = th.nn.CrossEntropyLoss()

print("Model initialized.")

# %%
# TRAIN MODEL
initial_record()

model, preds, probas = train_fg(
    model,
    optimizer,
    loss_fn,
    features,
    labels,
    g,
    g,
    test_mask,
    device,
    args.n_epochs,
    args.threshold,
    args.compute_metrics
)

print("Training finished successfully.")

# %%
# SAVE MODEL
save_model(g, model, args.model_dir, id_to_node, mean, std)
print("Model saved to:", args.model_dir)
