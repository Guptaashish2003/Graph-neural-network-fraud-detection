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
    """Convert string to float, handling 'True', 'False', NaN, empty strings."""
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
# LOAD NODE FEATURES
# ============================================================
def get_features(id_to_node, node_features_file):
    """
    Load features from CSV and register nodes in id_to_node.
    Returns feature matrix and dict of newly added nodes.
    """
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
    """Load edges from CSV file."""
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
# CONSTRUCT GRAPH - WITH BUILT-IN ALIGNMENT
# ============================================================
def construct_graph(training_dir, edges, nodes, target_node_type):
    """
    Build heterogeneous graph from edge lists and features.
    Automatically aligns features to match graph node count.
    
    Returns:
        g: DGL heterograph
        features: Aligned numpy feature matrix
        target_map: Dict mapping target node IDs to indices
        id_to_node: Full dict of all node type mappings
    """

    id_to_node = {target_node_type: {}}
    graphs = {}

    # ---------------------------------------------
    # STEP 1: Load features FIRST
    # ---------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 1: Loading features")
    logger.info("=" * 60)
    
    feature_path = os.path.join(training_dir, nodes)
    features, new_nodes = get_features(id_to_node[target_node_type], feature_path)
    
    initial_node_count = len(id_to_node[target_node_type])
    logger.info(f"Loaded {initial_node_count} {target_node_type} nodes from features.csv")

    # ---------------------------------------------
    # STEP 2: Process all edge files
    # ---------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 2: Processing edge files")
    logger.info("=" * 60)

    nodes_added_from_edges = 0

    for edge_file in edges:
        path = os.path.join(training_dir, edge_file)

        src, dst = load_edges(path)

        src_type = target_node_type
        dst_type = edge_file.replace("relation_", "").replace("_edgelist.csv", "")

        logger.info(f"Read edges for {src_type} <-> {dst_type}")

        if dst_type not in id_to_node:
            id_to_node[dst_type] = {}

        src_idx, dst_idx = [], []

        for s, d in zip(src, dst):
            # Register source node (TransactionID)
            if s not in id_to_node[src_type]:
                logger.warning(f"⚠ Edge references unknown {src_type}: {s}")
                id_to_node[src_type][s] = len(id_to_node[src_type])
                nodes_added_from_edges += 1

            # Register destination node
            if d not in id_to_node[dst_type]:
                id_to_node[dst_type][d] = len(id_to_node[dst_type])

            src_idx.append(id_to_node[src_type][s])
            dst_idx.append(id_to_node[dst_type][d])

        graphs[(src_type, dst_type)] = (src_idx, dst_idx)

    final_node_count = len(id_to_node[target_node_type])
    logger.info(f"After edge processing: {final_node_count} {target_node_type} nodes")
    
    if nodes_added_from_edges > 0:
        logger.warning(f"⚠ {nodes_added_from_edges} nodes were added from edge files")

    # ---------------------------------------------
    # STEP 3: Align features to final node count
    # ---------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 3: Aligning features")
    logger.info("=" * 60)
    
    num_graph_nodes = len(id_to_node[target_node_type])
    num_feat_rows = features.shape[0]

    logger.info(f"Graph nodes: {num_graph_nodes}")
    logger.info(f"Feature rows: {num_feat_rows}")

    if num_graph_nodes == num_feat_rows:
        logger.info("✓ Features already aligned")
    elif num_graph_nodes > num_feat_rows:
        diff = num_graph_nodes - num_feat_rows
        logger.warning(f"⚠ Adding {diff} zero-padded feature rows")
        dummy = np.zeros((diff, features.shape[1]), dtype=np.float32)
        features = np.vstack([features, dummy])
        logger.info(f"✓ Features padded to shape: {features.shape}")
    else:
        diff = num_feat_rows - num_graph_nodes
        logger.warning(f"⚠ Truncating {diff} extra feature rows")
        features = features[:num_graph_nodes]
        logger.info(f"✓ Features truncated to shape: {features.shape}")

    # ---------------------------------------------
    # STEP 4: Build DGL heterograph
    # ---------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 4: Building DGL heterograph")
    logger.info("=" * 60)
    
    graph_data = {}
    for (src, dst), (s_idx, d_idx) in graphs.items():
        graph_data[(src, "rel", dst)] = (s_idx, d_idx)

    g = dgl.heterograph(graph_data)
    
    logger.info("✓ Heterograph successfully constructed")
    logger.info(f"  Node types: {len(g.ntypes)}")
    logger.info(f"  Edge types: {len(g.etypes)}")
    logger.info(f"  {target_node_type} nodes: {g.num_nodes(target_node_type)}")
    logger.info(f"  Feature matrix: {features.shape}")
    logger.info("=" * 60)

    # Final validation
    assert g.num_nodes(target_node_type) == features.shape[0], \
        f"Mismatch: {g.num_nodes(target_node_type)} nodes vs {features.shape[0]} features"

    return g, features, id_to_node[target_node_type], id_to_node


# ============================================================
# REMAINING FUNCTIONS
# ============================================================
def get_labels(id_to_node, n_nodes, target_node_type, labels_path, masked_nodes_path, additional_mask_rate=0):
    """Load labels and create train/test masks."""
    node_to_id = {v: k for k, v in id_to_node.items()}
    user_to_label = pd.read_csv(labels_path).set_index(target_node_type)
    labels = user_to_label.loc[map(int, pd.Series(node_to_id)[np.arange(n_nodes)].values)].values.flatten()
    masked_nodes = read_masked_nodes(masked_nodes_path)
    train_mask, test_mask = _get_mask(id_to_node, node_to_id, n_nodes, masked_nodes, additional_mask_rate)
    return labels, train_mask, test_mask


def read_masked_nodes(masked_nodes_path):
    """Read list of nodes to mask during training."""
    with open(masked_nodes_path, "r") as fh:
        return [line.strip() for line in fh]


def _get_mask(id_to_node, node_to_id, num_nodes, masked_nodes, additional_mask_rate):
    """Create train and test masks."""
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
    """Get list of edge files matching expression."""
    if "," in expr:
        return expr.split(",")
    files = os.listdir(directory)
    pattern = re.compile(expr)
    return [f for f in files if pattern.match(f)]