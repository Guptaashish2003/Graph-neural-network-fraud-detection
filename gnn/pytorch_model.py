import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl.function as fn


class HeteroRGCNLayer(nn.Module):
    def __init__(self, in_size, out_size, etypes):
        super().__init__()

        self.weight = nn.ModuleDict({
            etype: nn.Linear(in_size, out_size)
            for etype in etypes
        })

    def forward(self, G, feat_dict):

        # clean previous states (important!)
        for ntype in G.ntypes:
            if 'h' in G.nodes[ntype].data:
                del G.nodes[ntype].data['h']

        funcs = {}
        for srctype, etype, dsttype in G.canonical_etypes:

            if srctype not in feat_dict:
                continue

            Wh = self.weight[etype](feat_dict[srctype])
            G.nodes[srctype].data[f'Wh_{etype}'] = Wh

            funcs[etype] = (
                fn.copy_u(f'Wh_{etype}', 'm'),
                fn.mean('m', 'h')
            )

        G.multi_update_all(funcs, 'sum')

        return {ntype: G.nodes[ntype].data['h']
                for ntype in G.ntypes if 'h' in G.nodes[ntype].data}


class HeteroRGCN(nn.Module):
    def __init__(self, ntype_dict, etypes,
                 embedding_size, hidden_size, out_size, n_layers):
        super().__init__()

        # Trainable embeddings for non-target types
        self.embed = nn.ParameterDict({
            ntype: nn.Parameter(torch.Tensor(num_nodes, embedding_size))
            for ntype, num_nodes in ntype_dict.items()
            if ntype != 'target'
        })

        for emb in self.embed.values():
            nn.init.xavier_uniform_(emb)

        # Message-passing layers
        self.layers = nn.ModuleList()
        self.layers.append(HeteroRGCNLayer(embedding_size, hidden_size, etypes))

        for _ in range(n_layers - 1):
            self.layers.append(HeteroRGCNLayer(hidden_size, hidden_size, etypes))

        # Classifier
        self.classifier = nn.Linear(hidden_size, out_size)

    def forward(self, g, features):

        # Build dictionary for all node types
        h_dict = {ntype: emb for ntype, emb in self.embed.items()}
        h_dict['target'] = features  # real features

        # Message Passing
        for i, layer in enumerate(self.layers):
            h_dict = layer(g, h_dict)
            h_dict = {k: F.leaky_relu(v) for k, v in h_dict.items()}

        # Output for only target node type
        return self.classifier(h_dict['target'])


def get_model(ntype_dict, etypes, args, in_feats, num_classes, device):
    return HeteroRGCN(
        ntype_dict,
        etypes,
        args["embedding_size"],
        args["n_hidden"],
        num_classes,
        args["n_layers"]
    )
