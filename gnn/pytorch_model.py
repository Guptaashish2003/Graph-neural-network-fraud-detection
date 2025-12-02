import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl.function as fn


class HeteroRGCNLayer(nn.Module):
    def __init__(self, in_size_dict, out_size, canonical_etypes):
        """
        Heterogeneous RGCN layer that handles different input sizes per node type.
        
        Args:
            in_size_dict: Dict mapping node types to their input feature sizes
            out_size: Output feature size (same for all node types)
            canonical_etypes: List of canonical edge types (srctype, etype, dsttype)
        """
        super().__init__()
        
        self.in_size_dict = in_size_dict
        self.out_size = out_size
        
        # Create weight matrices for each canonical edge type
        self.weight = nn.ModuleDict()
        
        for srctype, etype, dsttype in canonical_etypes:
            edge_name = f"{srctype}_{etype}_{dsttype}"
            in_size = in_size_dict.get(srctype, list(in_size_dict.values())[0])
            self.weight[edge_name] = nn.Linear(in_size, out_size)
    
    def forward(self, G, feat_dict):
        """Forward pass with proper dimension handling."""
        # Clean previous aggregated features
        for ntype in G.ntypes:
            if 'h' in G.nodes[ntype].data:
                del G.nodes[ntype].data['h']
        
        funcs = {}
        
        for srctype, etype, dsttype in G.canonical_etypes:
            # Skip if source type has no features
            if srctype not in feat_dict:
                continue
            
            # Get edge name
            edge_name = f"{srctype}_{etype}_{dsttype}"
            
            # Get source features
            src_feat = feat_dict[srctype]
            
            # Apply transformation
            Wh = self.weight[edge_name](src_feat)
            
            # Store transformed features
            G.nodes[srctype].data[f'Wh_{edge_name}'] = Wh
            
            # Define message passing function
            # CRITICAL: Use canonical edge type tuple, not just etype string
            funcs[(srctype, etype, dsttype)] = (
                fn.copy_u(f'Wh_{edge_name}', 'm'),
                fn.mean('m', 'h')
            )
        
        # Aggregate messages
        G.multi_update_all(funcs, 'sum')
        
        # Return aggregated features
        return {ntype: G.nodes[ntype].data['h']
                for ntype in G.ntypes if 'h' in G.nodes[ntype].data}


class HeteroRGCN(nn.Module):
    def __init__(self, ntype_dict, canonical_etypes, target_ntype, in_feats,
                 embedding_size, hidden_size, out_size, n_layers):
        """
        Heterogeneous RGCN for fraud detection.
        
        Args:
            ntype_dict: Dict mapping node types to number of nodes
            canonical_etypes: List of canonical edge types (srctype, etype, dsttype)
            target_ntype: Target node type (e.g., 'TransactionID')
            in_feats: Input feature dimension for target nodes (e.g., 390)
            embedding_size: Embedding dimension for non-target nodes (e.g., 360)
            hidden_size: Hidden layer size
            out_size: Output size (number of classes)
            n_layers: Number of GNN layers
        """
        super().__init__()
        
        self.target_ntype = target_ntype
        self.n_layers = n_layers
        
        # Trainable embeddings for NON-target node types
        self.embed = nn.ParameterDict({
            ntype: nn.Parameter(torch.Tensor(num_nodes, embedding_size))
            for ntype, num_nodes in ntype_dict.items()
            if ntype != target_ntype
        })
        
        # Initialize embeddings
        for emb in self.embed.values():
            nn.init.xavier_uniform_(emb)
        
        # Build input size dictionary for first layer
        # Target node uses actual features (in_feats), others use embeddings
        first_layer_sizes = {}
        for ntype in ntype_dict.keys():
            if ntype == target_ntype:
                first_layer_sizes[ntype] = in_feats  # e.g., 390
            else:
                first_layer_sizes[ntype] = embedding_size  # e.g., 360
        
        # Build GNN layers
        self.layers = nn.ModuleList()
        
        # First layer: (in_feats for target, embedding_size for others) -> hidden_size
        self.layers.append(
            HeteroRGCNLayer(first_layer_sizes, hidden_size, canonical_etypes)
        )
        
        # Subsequent layers: hidden_size -> hidden_size
        for _ in range(n_layers - 1):
            hidden_dict = {ntype: hidden_size for ntype in ntype_dict.keys()}
            self.layers.append(
                HeteroRGCNLayer(hidden_dict, hidden_size, canonical_etypes)
            )
        
        # Final classifier (only for target nodes)
        self.classifier = nn.Linear(hidden_size, out_size)
    
    def forward(self, g, features):
        """
        Forward pass.
        
        Args:
            g: DGL heterograph
            features: Feature tensor for target nodes (already normalized)
        
        Returns:
            Logits for target nodes
        """
        # Build initial feature dictionary
        h_dict = {}
        
        # Add embeddings for non-target node types
        for ntype, emb in self.embed.items():
            h_dict[ntype] = emb
        
        # Add actual features for target node type
        h_dict[self.target_ntype] = features
        
        # Message passing through GNN layers
        for i, layer in enumerate(self.layers):
            h_dict = layer(g, h_dict)
            
            # Apply activation (except after last layer)
            if i < self.n_layers - 1:
                h_dict = {k: F.leaky_relu(v) for k, v in h_dict.items()}
        
        # Final classification (only for target nodes)
        if self.target_ntype in h_dict:
            return self.classifier(h_dict[self.target_ntype])
        else:
            raise RuntimeError(f"Target node type '{self.target_ntype}' not found in output")


def get_model(ntype_dict, etypes, args, in_feats, num_classes, device):
    """
    Factory function to create the model.
    
    Args:
        ntype_dict: Dict mapping node types to node counts
        etypes: List of edge types OR canonical edge types
        args: Dict or Namespace with model hyperparameters
        in_feats: Input feature dimension (for target nodes, e.g., 390)
        num_classes: Number of output classes
        device: torch device
    
    Returns:
        Initialized model on specified device
    """
    # Convert Namespace to dict if needed
    if hasattr(args, '__dict__') and not isinstance(args, dict):
        args = vars(args)
    
    # Extract parameters
    target_ntype = args.get("target_ntype", "TransactionID")
    embedding_size = args.get("embedding_size", 360)
    hidden_size = args.get("n_hidden", 32)
    n_layers = args.get("n_layers", 2)
    
    print(f"\nCreating HeteroRGCN model:")
    print(f"  Target node: {target_ntype}")
    print(f"  Target features: {in_feats} dims")
    print(f"  Embedding size: {embedding_size} dims")
    print(f"  Hidden size: {hidden_size}")
    print(f"  Layers: {n_layers}")
    print(f"  Output classes: {num_classes}")
    
    # etypes might be simple edge types or canonical tuples
    # We need canonical edge types, so check what we got
    if isinstance(etypes, list) and len(etypes) > 0:
        if isinstance(etypes[0], tuple):
            canonical_etypes = etypes
        else:
            # If we got simple edge type names, we can't proceed
            # This shouldn't happen as we pass g.canonical_etypes
            raise ValueError("Please pass canonical_etypes instead of simple etypes")
    else:
        canonical_etypes = etypes
    
    model = HeteroRGCN(
        ntype_dict,
        canonical_etypes,
        target_ntype,
        in_feats,  # Pass actual feature dimension
        embedding_size,
        hidden_size,
        num_classes,
        n_layers
    ).to(device)
    
    return model