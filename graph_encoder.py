import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import copy
import pdb


class GraphConvolutionLayer(nn.Module):
    def __init__(self, input_size, hidden_size, graph_drop):
        super(GraphConvolutionLayer, self).__init__()
        self.W = nn.Parameter(torch.Tensor(size=(input_size, hidden_size)))
        nn.init.xavier_uniform_(self.W, gain=nn.init.calculate_gain('relu'))
        self.bias = nn.Parameter(torch.Tensor(hidden_size))
        nn.init.zeros_(self.bias)

        self.drop = torch.nn.Dropout(p=graph_drop, inplace=False)

    def forward(self, input):
        nodes_embed, node_adj = input
        h = torch.matmul(nodes_embed, self.W.unsqueeze(0))
        sum_nei = torch.zeros_like(h)
        sum_nei += torch.matmul(node_adj, h)
        degs = torch.sum(node_adj, dim=-1).float().unsqueeze(dim=-1)
        norm = 1.0 / degs
        dst = sum_nei * norm + self.bias
        out = self.drop(torch.relu(dst))
        return nodes_embed + out, node_adj


def clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


def attention(query, key):
    N_bt, h, N_nodes, _ = query.shape
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(query.size(-1))
    return scores


class MultiHeadDotProductAttention(nn.Module):
    def __init__(self, edges, in_features: int, out_features: int, n_heads: int, dropout=0.0):
        super().__init__()

        self.h = n_heads
        self.d_k = out_features // n_heads
        self.edges = edges
        self.linear_layers = nn.ModuleList()
        for i in range(len(edges)):
            self.linear_layers.append(clones(nn.Linear(in_features, out_features), 2))
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, h: torch.Tensor, adj_mat: torch.Tensor):
        N_bt, N_nodes, _ = h.shape
        adj_mat = adj_mat.unsqueeze(1)
        scores = torch.zeros(N_bt, self.h, N_nodes, N_nodes).cuda()
        for edge in range(len(self.edges)):
            q, k = [l(x).view(N_bt, -1, self.h, self.d_k).transpose(1, 2) for l, x in
                    zip(self.linear_layers[edge], (h, h))]
            scores += attention(q, k).masked_fill(adj_mat != edge + 1, 0)
        scores = scores.masked_fill(scores == 0, -1e9)
        scores = self.dropout(scores)
        attn = F.softmax(scores, dim=-1)
        return attn.transpose(0, 1)


class AttentionGCNLayer(nn.Module):
    def __init__(self, edges, input_size, nhead=2, graph_drop=0.0, iters=2, attn_drop=0.0):
        super(AttentionGCNLayer, self).__init__()
        self.nhead = nhead
        self.graph_attention = MultiHeadDotProductAttention(edges, input_size, input_size, self.nhead, attn_drop)
        self.gcn_layers = nn.Sequential(
            *[GraphConvolutionLayer(input_size, input_size, graph_drop) for _ in range(iters)])
        self.blocks = nn.ModuleList([self.gcn_layers for _ in range(self.nhead)])

        self.aggregate_W = nn.Linear(input_size * nhead, input_size)

    def forward(self, nodes_embed, node_adj):
        output = []
        # nodes_embed = nodes_embed.unsqueeze(0)
        graph_attention = self.graph_attention(nodes_embed, node_adj)
        for cnt in range(0, self.nhead):
            hi, _ = self.blocks[cnt]((nodes_embed, graph_attention[cnt]))
            output.append(hi)
        output = torch.cat(output, dim=-1)
        return self.aggregate_W(output), graph_attention
    
    
class GRN(nn.Module):
    def __init__(self, e_emb, e_hidden, g_hidden, dp=0.1, layer=3, agg='gate'):
        super(GRN, self).__init__()
        # torch.manual_seed(12345)
        self.layer = layer
        self.dp = dp

        self.slstm = SGRU(e_emb, e_hidden, g_hidden)

        self.agg = agg

        self.gate = nn.Linear(2 * e_hidden, e_hidden)

        self.S = nn.Parameter(torch.tensor([0.]))

    def mean(self, x, m, smooth=0):
        mean = torch.matmul(m, x)
        return mean / (m.sum(2, True) + smooth)

    def sum(self, x, m):
        return torch.matmul(m, x)

    def forward(self, features, adjs, doc_emb, edge_features=None, edge_adjs=None):
        # def forward(self, features, adjs):
        ### [batch, wnum, e_hid]
        edge_h = None

        e_h = features.unsqueeze(0)

        e_hs = []
        wnum = e_h.shape[-2]
        # print("e_h", e_h.shape)
        adjs = adjs
        g_emb = doc_emb.unsqueeze(0)
        batch = 1
        e_hid = e_h.shape[-1]

        if edge_features is not None:
            edge_h = edge_features.unsqueeze(0)
            edgenum = wnum + edge_h.shape[-2]
            # print("edge_h", edge_h.shape)
            # print("edge_adjs",edge_adjs.shape)

        # print("e_h", e_h.shape,wnum,e_hid)
        for i in range(self.layer):

            if self.agg == 'gate':
               
                e_h_expand = e_h.unsqueeze(-2).expand(batch, wnum, wnum,
                                                      e_hid) 
                e_neigh_h = e_h_expand.transpose(-2, -3)  
                e_neigh_e_h = torch.cat((e_h_expand, e_neigh_h),dim=-1)  
                es = self.gate(e_neigh_e_h) 

                g3 = torch.sigmoid(es) 
                # two layer
                e_neigh_e_h = e_h_expand * adjs.unsqueeze(
                    -1) * g3  

                e_neigh_e_h = e_neigh_e_h.sum(2) 

            e_input = torch.cat((e_h, e_neigh_e_h), -1)
            # print("e_input",e_input.shape)

            # 2.update entity embedding
            e_h, g_emb = self.slstm(e_input, e_h, g_emb)
            # print("e_h_after_slstm", e_h.shape)

            if edge_features is not None:
                tmp_edgeh = torch.cat((edge_h, e_h), dim=1)
                # print("tmp_edgeh",tmp_edgeh.shape)
                tmp_edgeh_expand = tmp_edgeh.unsqueeze(-2).expand(batch, edgenum, edgenum,
                                                                  e_hid)  
                tmp_edge_neigh_h = tmp_edgeh_expand.transpose(-2, -3) 
                es = tmp_edge_neigh_h * edge_adjs.unsqueeze(-1)
                edge_input = torch.mean(es, dim=1)[:, :len(edge_features), :]

                
                edge_input = torch.cat((edge_h, edge_input), -1)

                edge_h, _ = self.slstm(edge_input, edge_h, None)

        if self.dp > 0:
            e_h = F.dropout(e_h, self.dp, self.training)
            e_hs.append(e_h)
            if edge_features is not None:
                edge_h = F.dropout(edge_h, self.dp, self.training)
        return e_h, edge_h, e_hs
    


class GRUCell(nn.Module):
    def __init__(self, x_dim, h_dim):
        super(GRUCell, self).__init__()
        self.r = nn.Linear(x_dim + h_dim, h_dim, True)  
        self.z = nn.Linear(x_dim + h_dim, h_dim, True)  

        self.c = nn.Linear(x_dim, h_dim, True)  
        self.u = nn.Linear(h_dim, h_dim, True) 

    def forward(self, x, h):
        rz_input = torch.cat((x, h), -1)
    
        r = torch.sigmoid(self.r(rz_input))
        z = torch.sigmoid(self.z(rz_input))

        u = torch.tanh(self.c(x) + r * self.u(h))

        new_h = z * h + (1 - z) * u
        return new_h    

class SGRU(nn.Module):
    def __init__(self, e_emb, eh_dim, g_dim):
    #def __init__(self, e_emb, eh_dim):
        super(SGRU, self).__init__()

        self.e_gru = GRUCell(e_emb+eh_dim+g_dim, eh_dim)  
        self.g_gru = GRUCell(eh_dim, g_dim)  
        self.e_nog_gru = GRUCell(e_emb+eh_dim, eh_dim)
    
    def forward(self, ei, eh, g=None):

       
        new_g  = None
        if g is not None:
            g_expand_e = g.unsqueeze(1).expand(eh.size(0), eh.size(1), g.size(-1))
            x = torch.cat((ei, g_expand_e), -1)
            new_eh = self.e_gru(x, eh)
            eh_mean = torch.mean(new_eh,dim=1)

            new_g = self.g_gru(eh_mean,g)
            #new_eh = self.e_gru(ei, eh)
        else:
            new_eh = self.e_nog_gru(ei, eh)
        return new_eh, new_g