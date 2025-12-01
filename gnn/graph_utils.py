import os
import re
import csv
import dgl
import numpy as np
import pandas as pd
import logging

# ============================================================
# LOGGER
# ============================================================
def get_logger(name="graph_utils"):
    logger = logging.getLogger(name)
    if not logger.handlers:
        log_format = "%(asctime)s [%(levelname)s] %(message)s"
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(log_format))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger

logger = get_logger()


# ============================================================
# SAFE FLOAT PARSER
# ============================================================
def safe_float(x):
    if x is None:
        return 0.0

    x = str(x).strip()

    if x == "" or x.lower() == "nan":
        return 0.0

    if x.lower() == "true":
        return 1.0

    if x.lower() == "false":
        return 0.0

    try:
        return float(x)
    except:
        return 0.0


# ============================================================
# LOAD NODE FEATURES SAFELY
# ============================================================
def get_features(id_to_node, node_features_file):
    logger.info(f"Loading target node features from {node_features_file}")

    features = []
    new_nodes = {}

    with open(node_features_file, "r") as f:
        reader = csv.reader(f)

        for row in reader:
            if len(row) < 2:
                continue

            node_id = row[0]
            raw_features = row[1:]

            # Safe float conversion
            feat_vector = np.array([safe_float(v) for v in raw_features], dtype=np.float32)

            features.append(feat_vector)

            # Assign node index if missing
            if node_id not in id_to_node:
                id_to_node[node_id] = len(id_to_node)
                new_nodes[node_id] = id_to_node[node_id]

    features = np.vstack(features)
    logger.info(f"Feature matrix shape = {features.shape}")

    return features, new_nodes


# ============================================================
# LOAD EDGE LIST FILE
# ============================================================
def load_edges(edge_file):
    logger.info(f"Loading edges from {edge_file}")
    src_nodes, dst_nodes = [], []

    with open(edge_file, "r") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 2:
                continue
            src_nodes.append(parts[0])
            dst_nodes.append(parts[1])

    return src_nodes, dst_nodes


# ============================================================
# CONSTRUCT GRAPH
# ============================================================
def construct_graph(training_dir, edges, nodes, target_node_type):

    id_to_node = {target_node_type: {}}
    graphs = {}

    logger.info("Processing edge list files...")

    for edge_file in edges:
        path = os.path.join(training_dir, edge_file)

        src, dst = load_edges(path)

        src_type = target_node_type
        dst_type = edge_file.replace("relation_", "").replace("_edgelist.csv", "")

        logger.info(f"Read edges for {src_type} < {dst_type}>")

        if dst_type not in id_to_node:
            id_to_node[dst_type] = {}

        src_idx, dst_idx = [], []

        for s, d in zip(src, dst):

            if s not in id_to_node[src_type]:
                id_to_node[src_type][s] = len(id_to_node[src_type])

            if d not in id_to_node[dst_type]:
                id_to_node[dst_type][d] = len(id_to_node[dst_type])

            src_idx.append(id_to_node[src_type][s])
            dst_idx.append(id_to_node[dst_type][d])

        graphs[(src_type, dst_type)] = (src_idx, dst_idx)

    # ---------------------------------------------
    # Load Target FEATURES
    # ---------------------------------------------
    feature_path = os.path.join(training_dir, nodes)
    features, new_nodes = get_features(id_to_node[target_node_type], feature_path)

    # ---------------------------------------------
    # Build hetero graph
    # ---------------------------------------------
    graph_data = {}
    for (src, dst), (s_idx, d_idx) in graphs.items():
        graph_data[(src, "rel", dst)] = (s_idx, d_idx)

    g = dgl.heterograph(graph_data)
    logger.info("Heterograph successfully constructed.")

    return g, features, id_to_node[target_node_type], id_to_node


# ============================================================
# REMAINING ORIGINAL FUNCTIONS (UNCHANGED)
# ============================================================
def get_labels(id_to_node, n_nodes, target_node_type, labels_path, masked_nodes_path, additional_mask_rate=0):
    node_to_id = {v: k for k, v in id_to_node.items()}
    user_to_label = pd.read_csv(labels_path).set_index(target_node_type)
    labels = user_to_label.loc[map(int, pd.Series(node_to_id)[np.arange(n_nodes)].values)].values.flatten()
    masked_nodes = read_masked_nodes(masked_nodes_path)
    train_mask, test_mask = _get_mask(id_to_node, node_to_id, n_nodes, masked_nodes, additional_mask_rate)
    return labels, train_mask, test_mask


def read_masked_nodes(masked_nodes_path):
    with open(masked_nodes_path, "r") as fh:
        return [line.strip() for line in fh]


def _get_mask(id_to_node, node_to_id, num_nodes, masked_nodes, additional_mask_rate):
    train_mask = np.ones(num_nodes)
    test_mask = np.zeros(num_nodes)

    for node_id in masked_nodes:
        train_mask[id_to_node[node_id]] = 0
        test_mask[id_to_node[node_id]] = 1

    if additional_mask_rate and additional_mask_rate < 1:
        unmasked = np.array([i for i in range(num_nodes) if node_to_id[i] not in masked_nodes])
        extra_mask = np.random.permutation(unmasked)[:int(additional_mask_rate * num_nodes)]
        train_mask[extra_mask] = 0

    return train_mask, test_mask


def get_edgelists(expr, directory):
    if "," in expr:
        return expr.split(",")
    files = os.listdir(directory)
    pattern = re.compile(expr)
    return [f for f in files if pattern.match(f)]



# import os
# import re
# import dgl
# import numpy as np
# import torch as th
# import logging
# import pandas as pd
# def safe_float(x):
#     """
#     Convert a string to float safely:
#     - 'True'  -> 1.0
#     - 'False' -> 0.0
#     - '' or nan -> 0.0
#     - invalid → 0.0
#     """
#     if x is None:
#         return 0.0

#     s = str(x).strip()

#     if s.lower() in ["", "nan", "none"]:
#         return 0.0
#     if s.lower() == "true":
#         return 1.0
#     if s.lower() == "false":
#         return 0.0

#     try:
#         return float(s)
#     except:
#         return 0.0



# # ===============================================================
# #  SAFELY LOAD FEATURES.CSV
# # ===============================================================

# def get_features(id_to_node, filename):
#     """
#     features.csv format:
#     TransactionID, feat1, feat2, feat3, ...
#     """
#     logger.info(f"Loading features from: {filename}")

#     features = []
#     new_nodes = {}

#     with open(filename, "r") as f:
#         reader = csv.reader(f)

#         for row in reader:
#             if len(row) < 2:
#                 continue  # skip broken lines

#             node_id = row[0]
#             raw_feats = row[1:]

#             # Convert to floats safely
#             feat_vector = np.array([safe_float(v) for v in raw_feats], dtype=np.float32)
#             features.append(feat_vector)

#             if node_id not in id_to_node:
#                 id_to_node[node_id] = len(id_to_node)
#                 new_nodes[node_id] = id_to_node[node_id]

#     features = np.vstack(features)

#     logger.info(f"Feature matrix loaded: shape={features.shape}")
#     return features, new_nodes



# # ===============================================================
# #  LOAD A SINGLE EDGE FILE
# # ===============================================================

# def load_edges(edge_file):
#     src = []
#     dst = []

#     with open(edge_file, "r") as f:
#         for line in f:
#             parts = line.strip().split(",")
#             if len(parts) < 2:
#                 continue
#             src.append(parts[0])
#             dst.append(parts[1])

#     return src, dst



# # ===============================================================
# #  CORE GRAPH BUILDER
# # ===============================================================

# def construct_graph(training_dir, edges, features_file, target_ntype):
#     """
#     Build heterogeneous graph from:
#     - 52 edge lists
#     - features.csv
#     """

#     logger.info("Starting heterogeneous graph construction...")

#     id_to_node = {target_ntype: {}}   # map TransactionID -> integer node_id
#     graphs = {}

#     # ------------------------------------------------------
#     # LOAD ALL EDGE FILES
#     # ------------------------------------------------------
#     logger.info("Loading edge list files...")

#     for edge_file in edges:
#         path = os.path.join(training_dir, edge_file)

#         dst_type = edge_file.replace("relation_", "").replace("_edgelist.csv", "")
#         src_type = target_ntype  # always TransactionID → relation

#         logger.info(f"Reading edges: {src_type} < {dst_type} >  from  {path}")

#         if dst_type not in id_to_node:
#             id_to_node[dst_type] = {}

#         src_raw, dst_raw = load_edges(path)
#         src_idx = []
#         dst_idx = []

#         # assign integer IDs
#         for s, d in zip(src_raw, dst_raw):

#             if s not in id_to_node[src_type]:
#                 id_to_node[src_type][s] = len(id_to_node[src_type])
#             if d not in id_to_node[dst_type]:
#                 id_to_node[dst_type][d] = len(id_to_node[dst_type])

#             src_idx.append(id_to_node[src_type][s])
#             dst_idx.append(id_to_node[dst_type][d])

#         graphs[(src_type, dst_type)] = (src_idx, dst_idx)

#     # ------------------------------------------------------
#     # LOAD FEATURES.CSV SAFELY
#     # ------------------------------------------------------
#     features, new_nodes = get_features(id_to_node[target_ntype],
#                                        os.path.join(training_dir, features_file))

#     # ------------------------------------------------------
#     # BUILD DGL HETEROGRAPH
#     # ------------------------------------------------------
#     logger.info("Constructing DGL heterograph...")

#     graph_data = {}
#     for (src, dst), (src_idx, dst_idx) in graphs.items():
#         graph_data[(src, "rel", dst)] = (src_idx, dst_idx)

#     g = dgl.heterograph(graph_data)

#     logger.info("Graph construction finished.")
#     logger.info(f"Graph node types: {g.ntypes}")
#     logger.info(f"Graph edge types: {g.etypes}")

#     return g, features, id_to_node[target_ntype], id_to_node

# def get_labels(id_to_node, n_nodes, target_node_type, labels_path, masked_nodes_path, additional_mask_rate=0):
#     """
#     :param id_to_node: dictionary mapping node names(id) to dgl node idx
#     :param n_nodes: number of user nodes in the graph
#     :param target_node_type: column name for target node type
#     :param labels_path: filepath containing labelled nodes
#     :param masked_nodes_path: filepath containing list of nodes to be masked
#     :param additional_mask_rate: additional_mask_rate: float for additional masking of nodes with labels during training
#     :return: (list, list) train and test mask array
#     """
#     node_to_id = {v: k for k, v in id_to_node.items()}
#     user_to_label = pd.read_csv(labels_path).set_index(target_node_type)
#     labels = user_to_label.loc[map(int, pd.Series(node_to_id)[np.arange(n_nodes)].values)].values.flatten()
#     masked_nodes = read_masked_nodes(masked_nodes_path)
#     train_mask, test_mask = _get_mask(id_to_node, node_to_id, n_nodes, masked_nodes,
#                                       additional_mask_rate=additional_mask_rate)
#     return labels, train_mask, test_mask


# def read_masked_nodes(masked_nodes_path):
#     """
#     Returns a list of nodes extracted from the path passed in

#     :param masked_nodes_path: filepath containing list of nodes to be masked i.e test users
#     :return: list
#     """
#     with open(masked_nodes_path, "r") as fh:
#         masked_nodes = [line.strip() for line in fh]
#     return masked_nodes


# def _get_mask(id_to_node, node_to_id, num_nodes, masked_nodes, additional_mask_rate):
#     """
#     Returns the train and test mask arrays

#     :param id_to_node: dictionary mapping node names(id) to dgl node idx
#     :param node_to_id: dictionary mapping dgl node idx to node names(id)
#     :param num_nodes: number of user/account nodes in the graph
#     :param masked_nodes: list of nodes to be masked during training, nodes without labels
#     :param additional_mask_rate: float for additional masking of nodes with labels during training
#     :return: (list, list) train and test mask array
#     """
#     train_mask = np.ones(num_nodes)
#     test_mask = np.zeros(num_nodes)
#     for node_id in masked_nodes:
#         train_mask[id_to_node[node_id]] = 0
#         test_mask[id_to_node[node_id]] = 1
#     if additional_mask_rate and additional_mask_rate < 1:
#         unmasked = np.array([idx for idx in range(num_nodes) if node_to_id[idx] not in masked_nodes])
#         yet_unmasked = np.random.permutation(unmasked)[:int(additional_mask_rate*num_nodes)]
#         train_mask[yet_unmasked] = 0
#     return train_mask, test_mask


# def _get_node_idx(id_to_node, node_type, node_id, ptr):
#     if node_type in id_to_node:
#         if node_id in id_to_node[node_type]:
#             node_idx = id_to_node[node_type][node_id]
#         else:
#             id_to_node[node_type][node_id] = ptr
#             node_idx = ptr
#             ptr += 1
#     else:
#         id_to_node[node_type] = {}
#         id_to_node[node_type][node_id] = ptr
#         node_idx = ptr
#         ptr += 1

#     return node_idx, id_to_node, ptr


# def parse_edgelist(edges, id_to_node, header=False, source_type='user', sink_type='user'):
#     """
#     Parse an edgelist path file and return the edges as a list of tuple
#     :param edges: path to comma separated file containing bipartite edges with header for edgetype
#     :param id_to_node: dictionary containing mapping for node names(id) to dgl node indices
#     :param header: boolean whether or not the file has a header row
#     :param source_type: type of the source node in the edge. defaults to 'user' if no header
#     :param sink_type: type of the sink node in the edge. defaults to 'user' if no header.
#     :return: (list, dict) a list containing edges of a single relationship type as tuples and updated id_to_node dict.
#     """
#     edge_list = []
#     rev_edge_list = []
#     source_pointer, sink_pointer = 0, 0
#     with open(edges, "r") as fh:
#         for i, line in enumerate(fh):
#             source, sink = line.strip().split(",")
#             if i == 0:
#                 if header:
#                     source_type, sink_type = source, sink
#                 if source_type in id_to_node:
#                     source_pointer = max(id_to_node[source_type].values()) + 1
#                 if sink_type in id_to_node:
#                     sink_pointer = max(id_to_node[sink_type].values()) + 1
#                 continue

#             source_node, id_to_node, source_pointer = _get_node_idx(id_to_node, source_type, source, source_pointer)
#             if source_type == sink_type:
#                 sink_node, id_to_node, source_pointer = _get_node_idx(id_to_node, sink_type, sink, source_pointer)
#             else:
#                 sink_node, id_to_node, sink_pointer = _get_node_idx(id_to_node, sink_type, sink, sink_pointer)

#             edge_list.append((source_node, sink_node))
#             rev_edge_list.append((sink_node, source_node))

#     return edge_list, rev_edge_list, id_to_node, source_type, sink_type


# def read_edges(edges, nodes=None):
#     """
#     Read edges and node features

#     :param edges: path to comma separated file containing all edges
#     :param nodes: path to comma separated file containing all nodes + features
#     :return: (list, list, list, dict) sources, sinks, features and id_to_node dictionary containing mappings
#     from node names(id) to dgl node indices
#     """
#     node_pointer = 0
#     id_to_node = {}
#     features = []
#     sources, sinks = [], []
#     if nodes is not None:
#         with open(nodes, "r") as fh:
#             for line in fh:
#                 node_feats = line.strip().split(",")
#                 node_id = node_feats[0]
#                 if node_id not in id_to_node:
#                     id_to_node[node_id] = node_pointer
#                     node_pointer += 1
#                     if len(node_feats) > 1:
#                         feats = np.array(list(map(float, node_feats[1:])))
#                         features.append(feats)
#         with open(edges, "r") as fh:
#             for line in fh:
#                 source, sink = line.strip().split(",")
#                 sources.append(id_to_node[source])
#                 sinks.append(id_to_node[sink])
#     else:
#         with open(edges, "r") as fh:
#             for line in fh:
#                 source, sink = line.strip().split(",")
#                 if source not in id_to_node:
#                     id_to_node[source] = node_pointer
#                     node_pointer += 1
#                 if sink not in id_to_node:
#                     id_to_node[sink] = node_pointer
#                     node_pointer += 1
#                 sources.append(id_to_node[source])
#                 sinks.append(id_to_node[sink])

#     return sources, sinks, features, id_to_node

# def get_logger(name="graph_utils"):
#     logger = logging.getLogger(name)
#     if not logger.handlers:
#         log_format = "%(asctime)s [%(levelname)s] %(message)s"
#         handler = logging.StreamHandler()
#         handler.setFormatter(logging.Formatter(log_format))
#         logger.addHandler(handler)
#         logger.setLevel(logging.INFO)
#     return logger

# logger = get_logger()

# def get_edgelists(edgelist_expression, directory):
#     if "," in edgelist_expression:
#         return edgelist_expression.split(",")
#     files = os.listdir(directory)
#     compiled_expression = re.compile(edgelist_expression)
#     return [filename for filename in files if compiled_expression.match(filename)]

