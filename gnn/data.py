import numpy as np
import pandas as pd


def get_labels(id_to_node, n_nodes, target_node_type, labels_path, masked_nodes_path, additional_mask_rate=0):
    """
    Load labels and create train/test masks.
    
    Args:
        id_to_node: Dict mapping node IDs (strings) to node indices (ints)
        n_nodes: Total number of target nodes
        target_node_type: Name of target node type (e.g., 'TransactionID')
        labels_path: Path to CSV with labels
        masked_nodes_path: Path to file with test node IDs
        additional_mask_rate: Additional masking rate for training
    
    Returns:
        labels: Array of labels
        train_mask: Array of training mask
        test_mask: Array of test mask
    """
    # Create reverse mapping: node_index -> node_id
    node_to_id = {v: k for k, v in id_to_node.items()}
    
    # Load labels CSV
    user_to_label = pd.read_csv(labels_path).set_index(target_node_type)
    
    # Initialize labels array
    labels = np.zeros(n_nodes, dtype=np.int64)
    
    # Map each node index to its label
    for node_idx in range(n_nodes):
        node_id = node_to_id[node_idx]
        
        # Convert node_id to int for label lookup
        try:
            node_id_int = int(node_id)
            if node_id_int in user_to_label.index:
                labels[node_idx] = user_to_label.loc[node_id_int].values[0]
            else:
                # Node not in labels file, default to 0 (not fraud)
                labels[node_idx] = 0
        except (ValueError, KeyError):
            # If conversion fails or not found, default to 0
            labels[node_idx] = 0
    
    # Load masked nodes (test set)
    masked_nodes = read_masked_nodes(masked_nodes_path)
    
    # Create train/test masks
    train_mask, test_mask = _get_mask(
        id_to_node, 
        node_to_id, 
        n_nodes, 
        masked_nodes,
        additional_mask_rate=additional_mask_rate
    )
    
    return labels, train_mask, test_mask


def read_masked_nodes(masked_nodes_path):
    """
    Read list of nodes to mask during training (test set).
    
    Args:
        masked_nodes_path: Path to file with one node ID per line
    
    Returns:
        List of node IDs (as strings)
    """
    with open(masked_nodes_path, "r") as fh:
        return [line.strip() for line in fh]


def _get_mask(id_to_node, node_to_id, num_nodes, masked_nodes, additional_mask_rate):
    """
    Create train and test masks.
    
    Args:
        id_to_node: Dict mapping node IDs to indices
        node_to_id: Dict mapping node indices to IDs
        num_nodes: Total number of nodes
        masked_nodes: List of node IDs to mask (test set)
        additional_mask_rate: Additional masking rate
    
    Returns:
        train_mask: Binary array (1=train, 0=masked)
        test_mask: Binary array (1=test, 0=not_test)
    """
    train_mask = np.ones(num_nodes)
    test_mask = np.zeros(num_nodes)
    
    # Mask nodes in test set
    for node_id in masked_nodes:
        if node_id in id_to_node:
            node_idx = id_to_node[node_id]
            train_mask[node_idx] = 0
            test_mask[node_idx] = 1
    
    # Additional masking for validation (optional)
    if additional_mask_rate and additional_mask_rate < 1:
        # Get unmasked node indices
        unmasked = np.array([
            idx for idx in range(num_nodes) 
            if node_to_id[idx] not in masked_nodes
        ])
        
        # Randomly mask additional nodes
        n_to_mask = int(additional_mask_rate * num_nodes)
        extra_mask = np.random.permutation(unmasked)[:n_to_mask]
        train_mask[extra_mask] = 0
    
    return train_mask, test_mask


def safe_float(x):
    """
    Convert feature string to float safely.
    Handles 'True', 'False', NaN, empty strings.
    """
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
    except ValueError:
        return 0.0