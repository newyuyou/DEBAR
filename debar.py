from concurrent.futures.thread import _threads_queues
import json
from collections import defaultdict
import random
from functools import partial
import pdb
from turtle import pd
import numpy as np
import redis
import sklearn
import pickle
import torch
from eveliver import (Logger, load_model, tensor_to_obj)
from trainer_torch_amp import Trainer, TrainerCallback
from transformers import AutoTokenizer, BertModel
from matrix_transformer import Encoder as MatTransformer
from graph_encoder import AttentionGCNLayer,GRN
from torch import nn
import torch.nn.functional as F
import os
from tqdm import tqdm
from buffer import Buffer
from utils import CAPACITY, BLOCK_SIZE, DEFAULT_MODEL_NAME, contrastive_pair, check_htb_debug, complete_h_t_debug
from utils import complete_h_t, check_htb, check_htb_debug
from utils import CLS_TOKEN_ID, SEP_TOKEN_ID, H_START_MARKER_ID, H_END_MARKER_ID, T_END_MARKER_ID, T_START_MARKER_ID
import math
from torch.nn import CrossEntropyLoss
#os.environ["CUDA_VISIBLE_DEVICES"] = "1"
from itertools import groupby
from pyg_graph import create_edges, create_graph, GCN, Attention, create_graph_single
from utils import DotProductSimilarity
from sentence_reordering import SentReOrdering
from sbert_wk import sbert
from itertools import product, combinations



def eval_performance(facts, pred_result):
    sorted_pred_result = sorted(pred_result, key=lambda x: x['score'], reverse=True)
    prec = []
    rec = []
    correct = 0
    total = len(facts)
    #pdb.set_trace()
    for i, item in enumerate(sorted_pred_result):
        if (item['entpair'][0], item['entpair'][1], item['relation']) in facts:
            correct += 1
        prec.append(float(correct) / float(i + 1))
        rec.append(float(correct) / float(total))
    auc = sklearn.metrics.auc(x=rec, y=prec)
    np_prec = np.array(prec)
    np_rec = np.array(rec)
    f1 = (2 * np_prec * np_rec / (np_prec + np_rec + 1e-20)).max()
    mean_prec = np_prec.mean()
    return {'prec': np_prec.tolist(), 'rec': np_rec.tolist(), 'mean_prec': mean_prec, 'f1': f1, 'auc': auc}

def expand(start, end, total_len, max_size):
    e_size = max_size - (end - start)
    _1 = start - (e_size // 2)
    _2 = end + (e_size - e_size // 2)
    if _2 - _1 <= total_len:
        if _1 < 0:
            _2 -= -1
            _1 = 0
        elif _2 > total_len:
            _1 -= (_2 - total_len)
            _2 = total_len
    else:
        _1 = 0
        _2 = total_len
    return _1, _2


def place_train_data(dataset):
    ep2d = dict()
    for key, doc1, doc2, label in dataset:
        if key not in ep2d:
            ep2d[key] = dict()
        if label not in ep2d[key]:
            ep2d[key][label] = list()
        ep2d[key][label].append([doc1, doc2, label])
    bags = list()
    for key, l2docs in ep2d.items():
        if len(l2docs) == 1 and 'n/a' in l2docs:
            bags.append([key, 'n/a', l2docs['n/a'], 'o'])
        else:
            labels = list(l2docs.keys())
            for label in labels:
                if label != 'n/a':
                    ds = l2docs[label]
                    if 'n/a' in l2docs:
                        ds.extend(l2docs['n/a'])
                    bags.append([key, label, ds, 'o'])
    bags.sort(key=lambda x: x[0] + '#' + x[1])
    return bags


def place_dev_data(dataset, single_path):
    ep2d = dict()
    for key, doc1, doc2, label in dataset:
        if key not in ep2d:
            ep2d[key] = dict()
        if label not in ep2d[key]:
            ep2d[key][label] = list()
        ep2d[key][label].append([doc1, doc2, label])
    bags = list()
    for key, l2docs in ep2d.items():
        if len(l2docs) == 1 and 'n/a' in l2docs:
            bags.append([key, ['n/a'], l2docs['n/a'], 'o'])
        else:
            labels = list(l2docs.keys())
            ds = list()
            for label in labels:
                if single_path and label != 'n/a':
                    ds.append(random.choice(l2docs[label]))
                else:
                    ds.extend(l2docs[label])
            if 'n/a' in labels:
                labels.remove('n/a')
            bags.append([key, labels, ds, 'o'])
    bags.sort(key=lambda x: x[0] + '#' + '#'.join(x[1]))
    return bags

def place_test_data(dataset, single_path):
    ep2d = dict()
    for data in dataset:
        key = data['h_id'] + '#' + data['t_id']
        doc1 = data['doc'][0]
        doc2 = data['doc'][1]
        label = 'n/a'
        if key not in ep2d:
            ep2d[key] = dict()
        if label not in ep2d[key]:
            ep2d[key][label] = list()
        ep2d[key][label].append([doc1, doc2, label])
    bags = list()
    for key, l2docs in ep2d.items():
        if len(l2docs) == 1 and 'n/a' in l2docs:
            bags.append([key, ['n/a'], l2docs['n/a'], 'o'])
        else:
            labels = list(l2docs.keys())
            ds = list()
            for label in labels:
                if single_path and label != 'n/a':
                    ds.append(random.choice(l2docs[label]))
                else:
                    ds.extend(l2docs[label])
            if 'n/a' in labels:
                labels.remove('n/a')
            bags.append([key, labels, ds, 'o'])
    bags.sort(key=lambda x: x[0] + '#' + '#'.join(x[1]))
    return bags



class Codred(torch.nn.Module):
    def __init__(self, args, num_relations):
        super().__init__()
        self.bert = BertModel.from_pretrained('bert-base-cased')
        weight = torch.ones(num_relations, dtype=torch.float32)
        weight[0] = 0.1
        self.d_model = 768
        self.reduced_dim = 256
        self.loss = torch.nn.CrossEntropyLoss(ignore_index=-1, weight=weight, reduction='none')
        self.aggregator = args.aggregator
        self.no_doc_pair_supervision = args.no_doc_pair_supervision
        self.matt = MatTransformer(h = 8 , d_model = self.d_model , hidden_size = 1024 , num_layers = 4 , device = torch.device(0))
        # self.edges = ['cross-ht', 'intra-all', 'cross-b']
        # self.graph_layers = nn.ModuleList(
        #         AttentionGCNLayer(self.edges, self.d_model, nhead=4, iters=2) for _ in
        #         range(2))
        self.GRN = GRN(768, 768, 768)
        self.wu = nn.Linear(self.d_model , self.d_model)
        self.wv = nn.Linear(self.d_model , self.d_model)
        self.wi = nn.Linear(self.d_model , self.d_model)
        self.ln1 = nn.Linear(self.d_model , self.d_model)
        self.gamma = 2
        self.alpha = 0.25
        self.beta = 0.01
        self.d_k = 64
        self.num_relations = num_relations
        # self.ent_emb = nn.Parameter(torch.zeros(2 , self.d_model))
        self.norm = nn.LayerNorm(self.d_model)
        self.predictor = nn.Linear(self.bert.config.hidden_size, num_relations)
        self.predictor1 = nn.Linear(self.bert.config.hidden_size, num_relations)

        
       
        self.use_relation_reasoning = getattr(args, 'use_relation_reasoning', False)

    def apply_relation_reasoning_on_features(self, rel_enco_m, entity_info=None, is_single_doc=False):

        if not self.use_relation_reasoning:
            return rel_enco_m
            
        original_features = rel_enco_m.clone()
        bs, num_entities, _, d = rel_enco_m.shape
        refined_features_2 = self.advanced_parametric_relation_reasoning(rel_enco_m, entity_info, num_steps=self.num_resaon_steps)

        
        return refined_features_2
    
    
    
    def _apply_entity_attention_reasoning(self, rel_enco_m, entity_info):

        bs, num_entities, _, d = rel_enco_m.shape
        
 
        flat_features = rel_enco_m.contiguous().view(bs, num_entities * num_entities, d)
        

        num_heads = 4
        head_dim = d // num_heads
        
        Q = self.reasoning_query(flat_features).contiguous().view(bs, num_entities * num_entities, num_heads, head_dim)
        K = self.reasoning_key(flat_features).contiguous().view(bs, num_entities * num_entities, num_heads, head_dim)
        V = self.reasoning_value(flat_features).contiguous().view(bs, num_entities * num_entities, num_heads, head_dim)
        

        attention_scores = torch.einsum('bnhd,bmhd->bnmh', Q, K) / (head_dim ** 0.5)
        attention_weights = F.softmax(attention_scores, dim=2)
        

        attended_features = torch.einsum('bnmh,bmhd->bnhd', attention_weights, V)
        attended_features = attended_features.contiguous().view(bs, num_entities * num_entities, d)
        

        attended_features = self.reasoning_output(attended_features)
        

        refined_features = attended_features.view(bs, num_entities, num_entities, d)
        
        refined_features = self.reasoning_layer_norm1(refined_features)
        
        return refined_features
    
    def _apply_relation_graph_reasoning(self, rel_enco_m, entity_info):

        bs, num_entities, _, d = rel_enco_m.shape
        

        adjacency = torch.eye(num_entities).unsqueeze(0).repeat(bs, 1, 1).to(rel_enco_m.device)
        

        if entity_info is not None:
            for i in range(0, num_entities, 2):
                if i + 1 < num_entities:
                    adjacency[:, i, i+1] = 1
                    adjacency[:, i+1, i] = 1

        neighbor_features = torch.bmm(adjacency, rel_enco_m.contiguous().view(bs, num_entities, num_entities * d))
        neighbor_features = neighbor_features.contiguous().view(bs, num_entities, num_entities, d)

        combined_features = torch.cat([rel_enco_m, neighbor_features], dim=-1)
        gate = torch.sigmoid(self.reasoning_gate(combined_features))
        refined_features = gate * rel_enco_m + (1 - gate) * neighbor_features

        refined_features = self.reasoning_layer_norm2(refined_features)
        
        return refined_features
    
    def advanced_parametric_relation_reasoning(self, logits, entity_info=None, num_steps=3):

        if len(logits.shape) == 3:
            n_e, _, num_relations = logits.shape
            bs = 1
            has_batch = False
            logits = logits.unsqueeze(0)
        else:
            bs, n_e, _, num_relations = logits.shape
            has_batch = True


        current_logits = logits
        

        for step in range(num_steps):

            flat_logits = current_logits.reshape(bs, n_e*n_e, num_relations)
            update_matrix = self.advanced_update_matrices[step]
            update_bias = self.advanced_update_biases[step]

            updated_flat = torch.matmul(flat_logits, update_matrix) + update_bias
            updated_logits = updated_flat.reshape(bs, n_e, n_e, num_relations)


            if step == num_steps - 1:

                relation_strength = torch.softmax(updated_logits, dim=-1)
                primary_relation = torch.max(relation_strength, dim=-1)[1] 

                adjacency = torch.zeros(bs, n_e, n_e, device=logits.device)
                for b in range(bs):
                    for i in range(n_e):
                        for j in range(n_e):
                            rel_type = primary_relation[b, i, j]

                            if rel_type == 0:  
                                adjacency[b, i, j] = 1.0
                            else:
                                adjacency[b, i, j] = 0.5

      
                row_sum = adjacency.sum(dim=2, keepdim=True)
                normalized_adjacency = adjacency / (row_sum + 1e-8)

              
                flat_updated = updated_logits.reshape(bs, n_e, n_e * num_relations)
                propagated = torch.bmm(normalized_adjacency, flat_updated)
                propagated_logits = propagated.reshape(bs, n_e, n_e, num_relations)

       
                combined = torch.cat([updated_logits, propagated_logits], dim=-1)
                gate_weights = torch.sigmoid(self.graph_gate(combined))
                current_logits = gate_weights * updated_logits + (1 - gate_weights) * propagated_logits
            else:
                current_logits = updated_logits

        
        if not has_batch:
            current_logits = current_logits.squeeze(0)

        return current_logits
        
    def get_path_index(self, i, j, bridge_range, un_bridge_range):

    
        path_noedge_count = 0
        path_edge_count = 0
        path_noedge_edge_count = 0

        last = bridge_range[-1]
        last_start = last[0]
        last_end = last[1]
        i_idx = 0
        j_idx = 0
        if i <= last_end and j <= last_end:
            for r_idx, r in enumerate(bridge_range):
                s = r[0]
                e = r[1]
                if i >= s and i <= e:
                    i_idx = r_idx
                    break
            for r_idx, r in enumerate(bridge_range):
                s = r[0]
                e = r[1]
                if j >= s and j <= e:
                    j_idx = r_idx
                    break
            if i_idx == j_idx:
                path_edge_count += 1
                # print("i,j is bridge ens")
        elif i > last_end and j > last_end:
            for r_idx, r in enumerate(un_bridge_range):
                s = r[0]
                e = r[1]
                if i >= s and i <= e:
                    i_idx = r_idx
                    break
            for r_idx, r in enumerate(un_bridge_range):
                s = r[0]
                e = r[1]
                if j >= s and j <= e:
                    j_idx = r_idx
                    break
            if i_idx == j_idx:
                path_noedge_count += 1
                # print("i,j is unbridge ens")
        elif i > last_end and j <= last_end:
            for r_idx, r in enumerate(un_bridge_range):
                s = r[0]
                e = r[1]
                if i >= s and i <= e:
                    i_idx = r_idx
                    break
            for r_idx, r in enumerate(bridge_range):
                s = r[0]
                e = r[1]
                if j >= s and j <= e:
                    j_idx = r_idx
                    break
            if i_idx == j_idx:
                path_noedge_edge_count += 1
                # print("iorj is unbridge ens")
        elif i <= last_end and j > last_end:
            for r_idx, r in enumerate(un_bridge_range):
                s = r[0]
                e = r[1]
                if i >= s and i <= e:
                    i_idx = r_idx
                    break
            for r_idx, r in enumerate(bridge_range):
                s = r[0]
                e = r[1]
                if j >= s and j <= e:
                    j_idx = r_idx
                    break
            if i_idx == j_idx:
                path_noedge_edge_count += 1
                # print("iorj is unbridge ens")
        # print("path_noedge_count",path_noedge_count,path_edge_count,path_noedge_edge_count)
        return path_noedge_count, path_edge_count, path_noedge_edge_count, i_idx, j_idx

        
        
    
    def aggregate_entity_embeddings(self, input_ids_h, input_ids_t, 
                         embedding_h, embedding_t,
                         entity_span_list_h, entity_span_list_t,
                         m_embed, bag_len,
                        sen_docs_h=None, sen_docs_t=None):
    
        def _process_side(input_ids, embedding, span_list, m_embed, sen_docs, is_head=True):
            main_embs = []
            main_dps = [] 
            unb_embs = []
            unb_keys = []
            unb_docs = {}

        
            b_span_dict = {}  # {span_key: {dp: [emb1, emb2]}}
            unb_span_dict = {} # {span_key: {dp: [emb1, emb2]}}

            for dp, (main_span, b_spans, sen_spans) in enumerate(span_list):
                try:
                   
                    main_emb = torch.max(embedding[dp, main_span[0]:main_span[-1]+1], dim=0)[0]
                    main_embs.append(main_emb)
                    main_dps.append(dp)  

                    for b_span in b_spans:
                        span_ids = input_ids[dp, b_span[0]+1:b_span[1]].tolist()
                        span_key = " ".join(map(str, span_ids))

                        if span_key not in b_span_dict:
                            b_span_dict[span_key] = {}
                        if dp not in b_span_dict[span_key]:
                            b_span_dict[span_key][dp] = []

                        emb = torch.max(embedding[dp, b_span[0]:b_span[1]+1], dim=0)[0]
                        b_span_dict[span_key][dp].append(emb)

                   
                    unb_spans = get_unbridge_en_idxs(input_ids[dp])
                    for b_span in unb_spans:
                        span_ids = input_ids[dp, b_span[0]+1:b_span[1]].tolist()
                        span_key = " ".join(map(str, span_ids))

                        if span_key not in unb_span_dict:
                            unb_span_dict[span_key] = {}
                        if dp not in unb_span_dict[span_key]:
                            unb_span_dict[span_key][dp] = []

                        emb = torch.max(embedding[dp, b_span[0]:b_span[1]+1], dim=0)[0]
                        unb_span_dict[span_key][dp].append(emb)

                    
                        if sen_spans is not None:
                            sen_spans_dp = sen_spans
                            s_idx = 0
                            while s_idx <= len(sen_spans_dp) - 2:
                                sen_start, sen_end = sen_spans_dp[s_idx], sen_spans_dp[s_idx+1]
                                if (s_idx//2) < len(sen_docs[dp]):
                                    sen_doc = sen_docs[dp][s_idx//2]
                                    if b_span[0] >= sen_start and b_span[1] <= sen_end:
                                        if span_key not in unb_docs:
                                            unb_docs[span_key] = {}
                                        if dp not in unb_docs[span_key]:
                                            unb_docs[span_key][dp] = sen_doc
                                s_idx += 2
                except IndexError as e:
                    continue

            
            for key in unb_span_dict:
                embs = []
                dps = []
                for dp in unb_span_dict[key]:
                    embs.extend(unb_span_dict[key][dp])
                    dps.append(dp)
                agg_emb = torch.logsumexp(torch.stack(embs), dim=0)
                unb_embs.append(agg_emb)
                unb_keys.append((key, dps))

           
            return main_embs, main_dps, b_span_dict, unb_embs, unb_keys, unb_docs

        
        h_embs, h_dps, h_b_span_dict, unb_embs_h, h_unb_keys, h_unb_docs = _process_side(
            input_ids_h, embedding_h, entity_span_list_h, m_embed, sen_docs_h, is_head=True)

        t_embs, t_dps, t_b_span_dict, unb_embs_t, t_unb_keys, t_unb_docs = _process_side(
            input_ids_t, embedding_t, entity_span_list_t, m_embed, sen_docs_t, is_head=False)

        
        common_dps = set(h_dps) & set(t_dps)

        
        h_dp_to_index = {}
        filtered_idx = 0
        for idx, dp in enumerate(h_dps):
            if dp in common_dps:
                h_dp_to_index[dp] = filtered_idx
                filtered_idx += 1

        t_dp_to_index = {}
        filtered_idx = 0
        for idx, dp in enumerate(t_dps):
            if dp in common_dps:
                t_dp_to_index[dp] = filtered_idx
                filtered_idx += 1

       
        filtered_h_embs = []
        for i, dp in enumerate(h_dps):
            if dp in common_dps:
                filtered_h_embs.append(h_embs[i])

        
        filtered_t_embs = []
        for i, dp in enumerate(t_dps):
            if dp in common_dps:
                filtered_t_embs.append(t_embs[i])

       
        combined_b_span_dict = h_b_span_dict.copy()
        for key, dp_dict in t_b_span_dict.items():
            if key not in combined_b_span_dict:
                combined_b_span_dict[key] = {}
            
            for dp, embs in dp_dict.items():
                if dp not in combined_b_span_dict[key]:
                    combined_b_span_dict[key][dp] = []
                combined_b_span_dict[key][dp].extend(embs)

       
        b_embs = []
        b_keys = []
        for key in combined_b_span_dict:
            embs = []
            dps = []
            
            for dp in combined_b_span_dict[key]:
                if dp in common_dps:
                    embs.extend(combined_b_span_dict[key][dp])
                    dps.append(dp)
            if embs:  
                agg_emb = torch.logsumexp(torch.stack(embs), dim=0)
                b_embs.append(agg_emb)
                b_keys.append((key, dps))

        
        b_embs = b_embs[:55]
        b_keys = b_keys[:55]

        
        def filter_side_entities(embs, keys, common_dps):
            filtered_embs = []
            filtered_keys = []
            for emb, (key, dps) in zip(embs, keys):
                filtered_dps = [dp for dp in dps if dp in common_dps]
                if filtered_dps:  
                    filtered_embs.append(emb)
                    filtered_keys.append((key, filtered_dps))
            return filtered_embs, filtered_keys

       
        unb_embs_h, h_unb_keys = filter_side_entities(unb_embs_h, h_unb_keys, common_dps)
        unb_embs_t, t_unb_keys = filter_side_entities(unb_embs_t, t_unb_keys, common_dps)

        
        def filter_unb_docs(unb_docs, common_dps):
            filtered_docs = {}
            for key in unb_docs:
                filtered_docs[key] = {dp: doc for dp, doc in unb_docs[key].items() if dp in common_dps}
                if not filtered_docs[key]:  
                    del filtered_docs[key]
            return filtered_docs

        h_unb_docs = filter_unb_docs(h_unb_docs, common_dps)
        t_unb_docs = filter_unb_docs(t_unb_docs, common_dps)

        assert len(filtered_h_embs) == len(filtered_t_embs)

        return {
            'h_embs': filtered_h_embs,
            't_embs': filtered_t_embs,
            'b_embs': b_embs,  
            'unb_embs_h': unb_embs_h,
            'unb_embs_t': unb_embs_t,
            'b_keys': b_keys,  
            'h_unb_keys': h_unb_keys,
            't_unb_keys': t_unb_keys,
            'h_unb_docs': h_unb_docs,
            't_unb_docs': t_unb_docs,
            'h_dp_to_index': h_dp_to_index,
            't_dp_to_index': t_dp_to_index
        }

    def forward(self, input_ids_h,input_ids_t,token_type_ids_h,token_type_ids_t, attention_mask_h,attention_mask_t,sents_docs_h,
            sents_docs_t, dplabel=None, rs=None, train=True):
        bag_len, seq_len = input_ids_h.size()
        # if bag_len>8:
        #     print("bag_len:", bag_len)
        if rs is not None or not train:
            
            embedding_h, _ = self.bert(input_ids_h, attention_mask=attention_mask_h, token_type_ids=token_type_ids_h, return_dict=False)
            embedding_t, _ = self.bert(input_ids_t, attention_mask=attention_mask_t, token_type_ids=token_type_ids_t, return_dict=False)
            p_embedding_h = embedding_h[:, 0, :]
            p_embedding_t = embedding_t[:, 0, :]
            m_embed = (p_embedding_h+p_embedding_t)/2
            _, entity_span_list_h = self.get_htb_ht(input_ids_h,h=True)
            _, entity_span_list_t = self.get_htb_ht(input_ids_t,h=False)
            results = self.aggregate_entity_embeddings(
                input_ids_h, input_ids_t, 
                embedding_h, embedding_t,
                entity_span_list_h, entity_span_list_t,
                m_embed, bag_len, sents_docs_h,sents_docs_t)
            h_embs = results['h_embs']
            t_embs = results['t_embs']
            b_embs = results['b_embs']
            # b_embs_h = results['b_embs_h']
            # b_embs_t = results['b_embs_t']
            unb_embs_h = results['unb_embs_h']
            unb_embs_t = results['unb_embs_t']
            # h_b_keys = results['h_b_keys']
            # t_b_keys = results['t_b_keys']
            b_keys = results['b_keys']
            h_unb_keys = results['h_unb_keys']
            t_unb_keys = results['t_unb_keys']
            h_unb_docs = results['h_unb_docs']
            t_unb_docs = results['t_unb_docs']
            h_dp_to_index = results['h_dp_to_index']
            t_dp_to_index = results['t_dp_to_index']
            
    
            
            features = []
            
            
            features.extend(b_embs)
            # features.extend(b_embs_h)
            # features.extend(b_embs_t)
            features.extend(unb_embs_h)
            features.extend(unb_embs_t)
            
            len_b_embs = len(b_embs)
            len_unb_embs = len(unb_embs_h) + len(unb_embs_t)
            
            
            start_index = -1
            for i in range(len(h_embs)):
                features.append(h_embs[start_index])
                start_index = start_index - 1
            
            start_index = -1
            for i in range(len(t_embs)):
                features.append(t_embs[start_index])
                start_index = start_index - 1
                

           
            total_num = len(features)
            adjs = np.zeros((total_num, total_num))
            
            
            h_start_idx = len_b_embs + len(unb_embs_h) + len(unb_embs_t)
            t_start_idx = len_b_embs + len(unb_embs_h) + len(unb_embs_t) + len(h_embs)
            
       
            h_indices = []
            for dp_idx in range(len(h_embs)):
                h_idx = h_start_idx + dp_idx
                h_indices.append(h_idx)
                
            t_indices = []
            for dp_idx in range(len(t_embs)):
                t_idx = t_start_idx + dp_idx
                t_indices.append(t_idx)



            for en_index in range(len(b_embs)): 
  
                key, dps = b_keys[en_index]

                for dp_index in dps:  
                    path_h_idx = h_indices[h_dp_to_index[dp_index]]
                    path_t_idx = t_indices[t_dp_to_index[dp_index]]

                    
                    bridge_idx = en_index

                    
                    adjs[path_h_idx][bridge_idx] = 1
                    adjs[bridge_idx][path_h_idx] = 1

                    
                    adjs[path_t_idx][bridge_idx] = 1
                    adjs[bridge_idx][path_t_idx] = 1

            
            for en_index in range(len(unb_embs_h) + len(unb_embs_t)):
                
                tmp_en_index = en_index

                
                if en_index < len(unb_embs_h):
                    unb_keys = h_unb_keys
                    unb_docs = h_unb_docs
                    offset = 0
                else:
                    unb_keys = t_unb_keys
                    unb_docs = t_unb_docs
                    offset = len(unb_embs_h)

                
                if unb_keys[tmp_en_index - offset][0] in unb_docs:
                    unb_doc = unb_docs[unb_keys[tmp_en_index - offset][0]]
                    for dp_index in unb_keys[tmp_en_index - offset][1]:
                        path_h_idx = h_indices[h_dp_to_index[dp_index]]
                        path_t_idx = t_indices[t_dp_to_index[dp_index]]

                        if dp_index in unb_doc:
                            
                            unb_idx = len_b_embs + en_index
                            # pdb.set_trace()
                            if unb_doc[dp_index] == 0:
                                adjs[path_h_idx][unb_idx] = 1
                                adjs[unb_idx][path_h_idx] = 1
                            elif unb_doc[dp_index] == 1:
                                adjs[path_t_idx][unb_idx] = 1
                                adjs[unb_idx][path_t_idx] = 1

            
            features = torch.stack(features, dim=0).cuda()
            adjs_torch = torch.from_numpy(adjs.copy()).type(torch.float32).cuda()
            
            
            doc_emb = torch.zeros_like(features[-1]).cuda()
            output, _, _ = self.GRN(
                features, 
                adjs_torch, 
                doc_emb
            )
            
            output = output.squeeze(0)

            
            start_index = -1

            r_embeddings = []
            for i in range(len(h_embs)):
                
                h_idx = h_indices[i]
                t_idx = t_indices[i]
                head_hid = features[h_idx] + output[h_idx]
                tail_hid = features[t_idx] + output[t_idx]
                r_embeddings.extend([head_hid, tail_hid])
            
            # print(len_b_embs)
            edge_output = features[:len_b_embs] + output[:len_b_embs]
            r_embeddings.extend(edge_output)
            # pdb.set_trace()
            # print("len(r_embeddings)",len( r_embeddings))
            r_embeddings = torch.stack(r_embeddings, dim=0)

            # del embedding_t,p_embedding_h,p_embedding_t,m_embed,h_embs,t_embs,b_embs_h,b_embs_t
            # torch.cuda.empty_cache()

            u = self.wu(r_embeddings)
            v = self.wv(r_embeddings)
            alpha = u.view(1, r_embeddings.shape[0], 1, r_embeddings.shape[-1]) + v.view(1, 1,
                                                                                         r_embeddings.shape[0],
                                                                                         r_embeddings.shape[-1])
            # print("alpha",alpha.shape)
            # print("len(r_embeddings)",len( r_embeddings))
            alpha = F.relu(alpha)

            rel_enco = F.relu(self.ln1(alpha))

            r_mask = torch.ones(1, r_embeddings.shape[0], r_embeddings.shape[0]).cuda()
            
            rel_enco_m = self.matt(rel_enco, r_mask)
            
            predict_logits = self.predictor(rel_enco_m)
            
           
            # if self.use_relation_reasoning:
            #     entity_info = {
            #         'num_h_embs': len(h_embs),
            #         'num_t_embs': len(t_embs),
            #         'num_b_embs': len_b_embs,
            #         'total_entities': r_embeddings.shape[0]
            #     }
            #     logits_new = self.apply_relation_reasoning_on_features(
            #         predict_logits, entity_info, is_single_doc=False
            #     )
            
            j = 0
            rel_enco_m_ht = []
            rel_enco_m_ht_add = []
            while j < 2 * len(h_embs):
                rel_enco_m_ht.append(predict_logits[0][j][j + 1])
                # rel_enco_m_ht_add.append(logits_new[0][j][j + 1])
                j += 2
            
            t_feature_m = torch.stack(rel_enco_m_ht)
            # t_feature_m_add = torch.stack(rel_enco_m_ht_add)
            # predict_logits = self.predictor(t_feature_m)
            # predict_logits_add = self.predictor1(t_feature_m_add)

            ht_logits = t_feature_m
            # ht_logits_add = t_feature_m + t_feature_m_add
            bag_logit = torch.max(ht_logits.transpose(0,1),dim=1)[0].unsqueeze(0)
            # bag_logit_add = torch.max(ht_logits_add.transpose(0,1),dim=1)[0].unsqueeze(0)
            path_logit = ht_logits
            # path_logit_add = ht_logits_add
           
            # pdb.set_trace()
        else:     # Inner doc
            embedding, _ = self.bert(input_ids_h, attention_mask=attention_mask_h, token_type_ids=token_type_ids_h, return_dict=False)
            _, entity_span_list = self.get_htb(input_ids_h) 
            path_logits = []
            path_logits_add = []
            ht_logits_flatten_list = []
            ht_logits_flatten_list_add = []
            for dp in range(0,bag_len):
                h_embs = []
                t_embs = []
                b_embs = []
                unb_embs = []
                
                b_keys = []
                unb_keys = []
                unb_docs = []
                features = []
                
                dp_embs = []
                r_embeddings = []

                bag_b_span_chunks = []
                bag_unb_span_chunks = []
                bag_sen_spans = []
                bag_sen_docs = []

                #try:
                    
                h_span = entity_span_list[dp][0]
                t_span = entity_span_list[dp][1]
                b_span_chunks = entity_span_list[dp][2]

                sen_spans = entity_span_list[dp][3]
                sents_dp_docs = sents_docs_h[dp]

                unb_span_chunks = get_unbridge_en_idxs(input_ids_h[dp])


                h_emb = torch.max(embedding[dp, h_span[0]:h_span[-1]+1], dim=0)[0]
                t_emb = torch.max(embedding[dp, t_span[0]:t_span[-1]+1], dim=0)[0]
                h_embs.append(h_emb)
                t_embs.append(t_emb)

                bag_b_span_chunks.append(b_span_chunks)
                bag_unb_span_chunks.append(unb_span_chunks)

                bag_sen_spans.append(sen_spans)
                bag_sen_docs.append(sents_dp_docs)

                tmp_embedding = embedding[dp].unsqueeze(0)
            

                tmp_b_embs, tmp_b_keys, _ = self.get_bag_en_embs(bag_b_span_chunks, input_ids_h,tmp_embedding, bag_len)

                tmp_unb_embs, tmp_unb_keys, tmp_unb_docs = self.get_bag_en_embs(
                    bag_unb_span_chunks,
                    input_ids_h,
                    tmp_embedding,
                    bag_len,
                    bag_sen_spans,
                    bag_sen_docs)

                b_embs = tmp_b_embs
                unb_embs = tmp_unb_embs

                b_keys = tmp_b_keys
                unb_keys = tmp_unb_keys

                unb_docs = tmp_unb_docs

                len_b_embs = len(b_embs)
                len_unb_embs = len(unb_embs)

                total_num = len(h_embs) + len(t_embs) + len_b_embs + len_unb_embs

                features.extend(b_embs)

                features.extend(unb_embs)

                start_index = -1
                for i in range(len(h_embs)):
                    features.append(h_embs[start_index])
                    features.append(t_embs[start_index])
                    start_index = start_index - 1


                adjs = np.zeros((total_num, total_num))

                
                h_start_idx = len_b_embs + len_unb_embs

                
                h_indices = []
                t_indices = []
                for dp_idx in range(len(h_embs)):
                    h_idx = h_start_idx + dp_idx * 2
                    t_idx = h_start_idx + dp_idx * 2 + 1
                    h_indices.append(h_idx)
                    t_indices.append(t_idx)

                edge_index = []
                edge_features = []
                edge_count = 0
                ###Each bridge entity in a path is connected to the head and tail entities of its own path
                for en_index in range(len(b_embs)):
                    # path_h_idx = start_index-1
                    # path_t_idx = start_index
                    tmp_b_index = en_index

                    for dp_index in b_keys[en_index][1]:
                        path_h_idx = h_indices[dp_index]
                        path_t_idx = t_indices[dp_index]

                        adjs[path_h_idx][tmp_b_index] = 1
                        adjs[tmp_b_index][path_h_idx] = 1

                        adjs[path_t_idx][tmp_b_index] = 1
                        adjs[tmp_b_index][path_t_idx] = 1

                ###Non-bridge entities connect to path head and tail entities
                for en_index in range(len(unb_embs)):
                    if unb_keys[en_index][0] in unb_docs:
                        unb_doc = unb_docs[unb_keys[en_index][0]]
                        for dp_index in unb_keys[en_index][1]:
                            path_h_idx = h_indices[dp_index]
                            path_t_idx = t_indices[dp_index]
                            if dp_index in unb_doc:
                                
                                tmp_b_index = len_b_embs + en_index
                                if unb_doc[dp_index][0] == 0:
                                    # if unb_doc[tmp_unb_key][b_index] == 0:
                                    adjs[path_h_idx][tmp_b_index] = 1
                                    adjs[tmp_b_index][path_h_idx] = 1

                                    # edge_count += 1
                                    # edge_dp_index.append(dp_index)
                                elif unb_doc[dp_index][0] == 1:
                                    # elif unb_doc[tmp_unb_key][b_index] == 1:
                                    adjs[path_t_idx][tmp_b_index] = 1
                                    adjs[tmp_b_index][path_t_idx] = 1

                features = torch.stack(features, dim=0).cuda()

                adjs_torch = torch.from_numpy(adjs.copy()).type(torch.float32).cuda()

                doc_emb = torch.zeros_like(features[-1]).cuda()

                # ne = features.size()[0]
                # features = features + self.row_emb[:ne].view(ne,1) + self.col_emb[:ne].view(ne,1)
                # if len(tmp_edge_features) == 0:
                
                output, edge_output, ehs = self.GRN(features, adjs_torch, doc_emb)

                ###used for GRN
                output = output.squeeze(0)

                start_index = -1

                r_embeddings = []
                for i in range(len(h_embs)):
                    
                    h_idx = h_indices[i]
                    t_idx = t_indices[i]
                    head_hid = features[h_idx] + output[h_idx]
                    tail_hid = features[t_idx] + output[t_idx]
                    
                    r_embeddings.extend([head_hid, tail_hid])

               
                edge_output = output[:len_b_embs] + features[:len_b_embs]
                r_embeddings.extend(edge_output)
                
               
                max_unb_entities = min(len_unb_embs, 10) 
                if max_unb_entities > 0:
                    unb_start_idx = len_b_embs  
                    selected_unb_features = features[unb_start_idx:unb_start_idx + max_unb_entities] + output[unb_start_idx:unb_start_idx + max_unb_entities]
                    r_embeddings.extend(selected_unb_features)
                
                r_embeddings = torch.stack(r_embeddings, dim=0)


                u = self.wu(r_embeddings)
                v = self.wv(r_embeddings)
                alpha = u.view(1, r_embeddings.shape[0], 1, r_embeddings.shape[-1]) + v.view(1, 1,
                                                                                             r_embeddings.shape[0],
                                                                                             r_embeddings.shape[-1])
                alpha = F.relu(alpha)

                rel_enco = F.relu(self.ln1(alpha))

                r_mask = torch.ones(1, r_embeddings.shape[0], r_embeddings.shape[0]).cuda()
                # print("r_mask", r_mask.shape)
                rel_enco_m = self.matt(rel_enco, r_mask)
                
                bs, es, es, d = rel_enco.size()
                
                predict_logits = self.predictor(rel_enco_m.reshape(bs, es, es, d))

                
                # if self.use_relation_reasoning:
                    
                #     max_unb_entities = min(len_unb_embs, 10)
                #     selected_unb_entities = max_unb_entities if max_unb_entities > 0 else 0
                    
                #     entity_info = {
                #         'num_h_embs': len(h_embs),
                #         'num_t_embs': len(t_embs), 
                #         'num_b_embs': len_b_embs,
                #         'num_selected_unb_embs': selected_unb_entities,  
                #         'total_entities': r_embeddings.shape[0],
                #         'h_indices': h_indices,
                #         't_indices': t_indices
                #     }
                #     predict_logits_add = self.apply_relation_reasoning_on_features(
                #         predict_logits, entity_info, is_single_doc=True
                #     )


                # predict_logits_add = self.predictor1(rel_enco_m_new.reshape(bs, es, es, d))

                ht_logits = []
                # ht_logits_add = []

                j = 0
                while j < 2 * len(h_embs):
                    ht_logits.append(predict_logits[0][j, j + 1])
                    # ht_logits.append(predict_logits[0][j+1, j])
                    # ht_logits_add.append(predict_logits[0][j, j + 1]+predict_logits_add[0][j, j + 1])
                    j += 2

                ht_logits = torch.stack(ht_logits)
                # ht_logits_add = torch.stack(ht_logits_add)
                _ht_logits_flatten = ht_logits.reshape(1, -1, self.num_relations)
                # _ht_logits_flatten_add = ht_logits_add.reshape(1, -1, self.num_relations)



                # ht_logits = predict_logits[0][:len(h_index), len(h_index):len(h_index)+len(t_index)]
                path_logits.append(ht_logits)
                # path_logits_add.append(ht_logits_add)
                ht_logits_flatten_list.append(_ht_logits_flatten)
                # ht_logits_flatten_list_add.append(_ht_logits_flatten_add)

                   
                # except Exception as e:
                #     print(e)
                #     pdb.set_trace()
            #pdb.set_trace()
            try:
                path_logit = torch.stack(path_logits).reshape(1, 1, -1, self.num_relations).squeeze(0).squeeze(0)
                # path_logit_add = torch.stack(path_logits_add).reshape(1, 1, -1, self.num_relations).squeeze(0).squeeze(0)
            except Exception as e:
                print(e)
                pdb.set_trace()


        if dplabel is not None and rs is None:
            ht_logits_flatten = torch.stack(ht_logits_flatten_list).squeeze(1)
            # ht_logits_flatten_add = torch.stack(ht_logits_flatten_list_add).squeeze(1)
            ht_fixed_low = (torch.ones_like(ht_logits_flatten)*8)[:,:,0].unsqueeze(-1)
            y_true = torch.zeros_like(ht_logits_flatten)
            for idx, dpl in enumerate(dplabel):
                y_true[idx, 0, dpl.item()] = 1
            bag_logit = path_logit
            # bag_logit_add = path_logit_add
            loss = self._multilabel_categorical_crossentropy(ht_logits_flatten, y_true, ht_fixed_low+2, ht_fixed_low)
            # loss_add = self._multilabel_categorical_crossentropy(ht_logits_flatten_add, y_true, ht_fixed_low+2, ht_fixed_low)
            # loss = loss + loss_add
        elif rs is not None:
            _, prediction = torch.max(bag_logit, dim=1)
            # _, prediction_add = torch.max(bag_logit_add, dim=1)
            if self.no_doc_pair_supervision:
                pass
            else:
                ht_logits_flatten = ht_logits.unsqueeze(1)
                # ht_logits_flatten_add = ht_logits_add.unsqueeze(1)
                y_true = torch.zeros_like(ht_logits_flatten)
                ht_fixed_low = (torch.ones_like(ht_logits_flatten)*8)[:,:,0].unsqueeze(-1)
                
                if rs.item() != 0:
                    for idx, dpl in enumerate(dplabel):
                        try:
                            y_true[idx, : , dpl.item()] = torch.ones_like(y_true[idx, : , dpl.item()])
                        except:
                            print("unmatched")
                            #pdb.set_trace()
                loss = self._multilabel_categorical_crossentropy(ht_logits_flatten, y_true, ht_fixed_low+2, ht_fixed_low)
                # loss_add = self._multilabel_categorical_crossentropy(ht_logits_flatten_add, y_true, ht_fixed_low+2, ht_fixed_low)
                # loss = loss + loss_add
        else:
            ht_logits_flatten = ht_logits.unsqueeze(1)
            # ht_logits_flatten_add = ht_logits_add.unsqueeze(1)
            ht_fixed_low = (torch.ones_like(ht_logits_flatten)*8)[:,:,0].unsqueeze(-1)
            _, prediction = torch.max(bag_logit, dim=1)
            # _, prediction_add = torch.max(bag_logit_add, dim=1)
            
            loss = None
            # loss_add = None
        prediction = [] 
        return loss, prediction, bag_logit, ht_logits_flatten.transpose(0,1), (ht_fixed_low+2).transpose(0,1)
    
    def get_bag_en_embs(self, bag_span_chunks, input_ids, embedding, bag_len, sen_spans=None,
                        sen_docs=None):
       
        b_embs_dp = []
        
        b_embs_key = []
        b_span_chunks_dict = {}
        
        unb_docs = {}
        for dp, b_span_chunks in enumerate(bag_span_chunks):
            for b_span in b_span_chunks:
                # print(b_span_chunks)
                # print(b_span)
                tmp = input_ids[dp, b_span[0]+1:b_span[1]].detach().tolist()
                # print(tmp)
                tmp = [str(i) for i in tmp]
                tmp = " ".join(tmp)
                # print("tmp_after", tmp)
                if tmp not in b_span_chunks_dict:
                    b_span_chunks_dict[tmp] = {}
                    
                if dp not in b_span_chunks_dict[tmp]:
                    b_span_chunks_dict[tmp][dp] = []
                    

                tmp_emb = embedding[dp, b_span[0]]
                b_span_chunks_dict[tmp][dp].append(tmp_emb)

               

                if sen_spans is not None:
                    sen_spans_dp = sen_spans[dp]

                    s_idx = 0

                    while s_idx <= len(sen_spans_dp) - 2:
                        sen_start = sen_spans_dp[s_idx]
                        sen_end = sen_spans_dp[s_idx + 1]
                        if (s_idx // 2) < len(sen_docs[dp]):
                            sen_doc = sen_docs[dp][s_idx // 2]
                            # print("len(sen_spans)", len(sen_spans))
                            b_start = b_span[0]
                            b_end = b_span[1]
                            if b_start >= sen_start and b_end <= sen_end:
                                if tmp not in unb_docs:
                                    unb_docs[tmp] = {}
                                if dp not in unb_docs[tmp]:
                                    unb_docs[tmp][dp] = []
                                    unb_docs[tmp][dp].append(sen_doc)

                        s_idx += 2

        for key in b_span_chunks_dict:
            b_emb = []
            tmp_dps = []
            for dp in b_span_chunks_dict[key]:
                for data in b_span_chunks_dict[key][dp]:
                    b_emb.append(data)
                    if dp not in tmp_dps:
                        tmp_dps.append(dp)
            b_emb = torch.logsumexp(torch.stack(b_emb), dim=0)

            b_embs_dp.append(b_emb)
            b_embs_key.append((key, tmp_dps))



        return b_embs_dp, b_embs_key, unb_docs


    def _multilabel_categorical_crossentropy(self, y_pred, y_true, cr_ceil, cr_low, ghm=True, r_dropout=True):
        # cr_low + 2 = cr_ceil
        y_pred = (1 - 2 * y_true) * y_pred  
        y_pred_neg = y_pred - y_true * 1e12  
        y_pred_pos = y_pred - (1 - y_true) * 1e12  
        y_pred_neg = torch.cat([y_pred_neg, cr_ceil], dim=-1)
        y_pred_pos = torch.cat([y_pred_pos, -cr_low], dim=-1)
        neg_loss = torch.logsumexp(y_pred_neg, dim=-1)
        pos_loss = torch.logsumexp(y_pred_pos, dim=-1)

        return ((neg_loss + pos_loss + cr_low.squeeze(-1) - cr_ceil.squeeze(-1))).mean()
    
    


    def graph_encode(self , ent_encode , rel_encode , ent_mask , rel_mask):
        bs , ne , d = ent_encode.size()
        ent_encode = ent_encode + self.ent_emb[0].view(1,1,d)
        rel_encode = rel_encode + self.ent_emb[1].view(1,1,1,d)
        rel_encode , ent_encode = self.graph_enc(rel_encode , ent_encode , rel_mask , ent_mask)
        return rel_encode

    def get_htb(self, input_ids):
        htb_mask_list = []
        htb_list_batch = []
        for pi in range(input_ids.size()[0]):
            #pdb.set_trace()
            tmp = torch.nonzero(input_ids[pi] - torch.full(([input_ids.size()[1]]), 1).to(input_ids.device))
            if tmp.size()[0] < input_ids.size()[0]:
                print(input_ids)
            try:
                h_starts = [i[0] for i in (input_ids[pi]==H_START_MARKER_ID).nonzero().detach().tolist()]
                h_ends = [i[0] for i in (input_ids[pi]==H_END_MARKER_ID).nonzero().detach().tolist()]
                t_starts = [i[0] for i in (input_ids[pi]==T_START_MARKER_ID).nonzero().detach().tolist()]
                t_ends = [i[0] for i in (input_ids[pi]==T_END_MARKER_ID).nonzero().detach().tolist()]
                # sen_starts = [i[0] for i in (input_ids[pi] == 101).nonzero().detach().tolist()]
                # sen_ends = [i[0] for i in (input_ids[pi] == 102).nonzero().detach().tolist()]
                sep_positions = (input_ids[pi] == 102).nonzero().squeeze(-1).detach().tolist()
                sen_starts = [0]  
                sen_ends = []

                
                for i, sep_pos in enumerate(sep_positions):
                    sen_ends.append(sep_pos) 
                    
                    if i < len(sep_positions) - 1:
                        next_start = sep_pos + 1
                        
                        while next_start < len(input_ids[pi]) and input_ids[pi][next_start] == 102:
                            next_start += 1
                        if next_start < len(input_ids[pi]):
                            sen_starts.append(next_start)
            
                if len(sen_starts) > len(sen_ends):
                    sen_ends.append(len(input_ids[pi]) - 1)
                # pdb.set_trace()
                sen_span = []
                
                for sen_start, sen_end in zip(sen_starts, sen_ends):
                    sen_span.append(sen_start)
                    sen_span.append(sen_end)
                    
                if len(h_starts) == len(h_ends):
                    h_start = h_starts[0]
                    h_end = h_ends[0]
                else:
                    for h_s in h_starts:
                        for h_e in h_ends:
                            if 0 < h_e - h_s < 20:
                                h_start = h_s
                                h_end = h_e
                                break
                if len(t_starts) == len(t_ends):
                    t_start = t_starts[0]
                    t_end = t_ends[0]
                else:
                    for t_s in t_starts:
                        for t_e in t_ends:
                            if 0 < t_e - t_s < 20:
                                t_start = t_s
                                t_end = t_e
                                break
                if h_end-h_start<=0 or t_end-t_start<=0:
                    # print(h_starts)
                    # print(h_ends)
                    # print(t_starts)
                    # print(t_ends)
                    # pdb.set_trace()
                    if h_end-h_start<=0:
                        for h_s in h_starts:
                            for h_e in h_ends:
                                if 0 < h_e - h_s < 20:
                                    h_start = h_s
                                    h_end = h_e
                                    break
                    if t_end-t_start<=0:
                        for t_s in t_starts:
                            for t_e in t_ends:
                                if 0 < t_e - t_s < 20:
                                    t_start = t_s
                                    t_end = t_e
                                    break
                    if h_end-h_start<=0 or t_end-t_start<=0:
                        pdb.set_trace()
                        
                b_spans = torch.nonzero(torch.gt(torch.full(([input_ids.size()[1]]), 99).to(input_ids.device), input_ids[pi])).squeeze(0).squeeze(1).detach().tolist()
                token_len = input_ids[pi].nonzero().size()[0]
                b_spans = [i for i in b_spans if i <= token_len-1]
                assert len(b_spans) >= 4
                #for i in [h_start, h_end, t_start, t_end]:
                for i in h_starts + h_ends + t_starts + t_ends:
                    b_spans.remove(i)
                h_span = [h_pos for h_pos in range(h_start, h_end+1)]
                t_span = [t_pos for t_pos in range(t_start, t_end+1)]
                h_mask = torch.zeros_like(input_ids[pi]).to(input_ids.device).scatter(0, torch.tensor(h_span).to(input_ids.device), 1)
                t_mask = torch.zeros_like(input_ids[pi]).to(input_ids.device).scatter(0, torch.tensor(t_span).to(input_ids.device), 1)
            except:# dps＜8
                #pdb.set_trace()
                h_span = []
                t_span = []
                h_mask = torch.zeros_like(input_ids[pi]).to(input_ids.device)
                t_mask = torch.zeros_like(input_ids[pi]).to(input_ids.device)
                b_spans = []
            b_span_ = []
            if len(b_spans) > 0 and len(b_spans)%2==0:
                b_span_chunks = [b_spans[i:i+2] for i in range(0,len(b_spans),2)]
                b_span = []
                for span in b_span_chunks:
                    b_span.extend([b_pos for b_pos in range(span[0], span[1]+1)])
                b_mask = torch.zeros_like(input_ids[pi]).to(input_ids.device).scatter(0, torch.tensor(b_span).to(input_ids.device), 1)
                b_span_.extend(b_span)
            elif len(b_spans) > 0 and len(b_spans)%2==1:
                b_span = []
                ptr = 0
                #pdb.set_trace()
                while(ptr<=len(b_spans)-1):
                    try:
                        if input_ids[pi][b_spans[ptr+1]] - input_ids[pi][b_spans[ptr]] == 1:
                            b_span.append([b_spans[ptr], b_spans[ptr+1]])
                            ptr += 2
                        else:
                            ptr += 1
                    except IndexError as e:
                        ptr += 1 
                for bs in b_span:
                    b_span_.extend(bs)
                    if len(b_span_)%2 != 0:
                        print(b_spans)
                b_span_chunks = [b_span_[i:i+2] for i in range(0,len(b_span_),2)]
                b_mask = torch.zeros_like(input_ids[pi]).to(input_ids.device).scatter(0, torch.tensor(b_span_).to(input_ids.device), 1)
            else:
                b_span_ = []
                b_span_chunks = []
                b_mask = torch.zeros_like(input_ids[pi])
            htb_mask = torch.concat([h_mask.unsqueeze(0), t_mask.unsqueeze(0), b_mask.unsqueeze(0)], dim=0)
            htb_mask_list.append(htb_mask)
            htb_list_batch.append([h_span, t_span, b_span_chunks,sen_span])
        htb_mask_batch = torch.stack(htb_mask_list,dim=0)
        return htb_mask_batch, htb_list_batch 


    def get_htb_ht(self, input_ids,h=True):
        htb_mask_list = []
        htb_list_batch = []
        if h:
            start_id = H_START_MARKER_ID
            end_id = H_END_MARKER_ID
        else:
            start_id = T_START_MARKER_ID
            end_id = T_END_MARKER_ID
        for pi in range(input_ids.size()[0]):
            #pdb.set_trace()
            tmp = torch.nonzero(input_ids[pi] - torch.full(([input_ids.size()[1]]), 1).to(input_ids.device))
            if tmp.size()[0] < input_ids.size()[0]:
                print(input_ids)
            try:
                h_starts = [i[0] for i in (input_ids[pi]==start_id).nonzero().detach().tolist()]
                h_ends = [i[0] for i in (input_ids[pi]==end_id).nonzero().detach().tolist()]
                # sen_starts = [i[0] for i in (input_ids[pi] == 101).nonzero().detach().tolist()]
                # # sen_ends = [0] * len(sen_starts)
                # sen_ends = [i[0] for i in (input_ids[pi] == 102).nonzero().detach().tolist()]
                sep_positions = (input_ids[pi] == 102).nonzero().squeeze(-1).detach().tolist()
                sen_starts = [0]  
                sen_ends = []

                
                for i, sep_pos in enumerate(sep_positions):
                    sen_ends.append(sep_pos) 

                    
                    if i < len(sep_positions) - 1:
                        next_start = sep_pos + 1
                        
                        while next_start < len(input_ids[pi]) and input_ids[pi][next_start] == 102:
                            next_start += 1
                        if next_start < len(input_ids[pi]):
                            sen_starts.append(next_start)
               
                if len(sen_starts) > len(sen_ends):
                    sen_ends.append(len(input_ids[pi]) - 1)
                sen_span = []
                for sen_start, sen_end in zip(sen_starts, sen_ends):
                    sen_span.append(sen_start)
                    sen_span.append(sen_end)
                if len(h_starts) == len(h_ends):
                    h_start = h_starts[0]
                    h_end = h_ends[0]
                else:
                    for h_s in h_starts:
                        for h_e in h_ends:
                            if 0 < h_e - h_s < 20:
                                h_start = h_s
                                h_end = h_e
                                break
    
                if h_end-h_start<=0:
                    # print(h_starts)
                    # print(h_ends)
                    # print(t_starts)
                    # print(t_ends)
                    # pdb.set_trace()
                    if h_end-h_start<=0:
                        for h_s in h_starts:
                            for h_e in h_ends:
                                if 0 < h_e - h_s < 20:
                                    h_start = h_s
                                    h_end = h_e
                                    break
        
                        
                b_spans = torch.nonzero(torch.gt(torch.full(([input_ids.size()[1]]), 99).to(input_ids.device), input_ids[pi])).squeeze(0).squeeze(1).detach().tolist()
                token_len = input_ids[pi].nonzero().size()[0]
                b_spans = [i for i in b_spans if i <= token_len-1]
                # assert len(b_spans) >= 2
                #for i in [h_start, h_end, t_start, t_end]:
                for i in h_starts + h_ends:
                    b_spans.remove(i)
                h_span = [h_pos for h_pos in range(h_start, h_end+1)]
                h_mask = torch.zeros_like(input_ids[pi]).to(input_ids.device).scatter(0, torch.tensor(h_span).to(input_ids.device), 1)
            except:# dps＜8
                #pdb.set_trace()
                h_span = []
                h_mask = torch.zeros_like(input_ids[pi]).to(input_ids.device)
                b_spans = []
                sen_span = []
            b_span_ = []
            if len(b_spans) > 0 and len(b_spans)%2==0:
                b_span_chunks = [b_spans[i:i+2] for i in range(0,len(b_spans),2)]
                b_span = []
                for span in b_span_chunks:
                    b_span.extend([b_pos for b_pos in range(span[0], span[1]+1)])
                b_mask = torch.zeros_like(input_ids[pi]).to(input_ids.device).scatter(0, torch.tensor(b_span).to(input_ids.device), 1)
                b_span_.extend(b_span)
            elif len(b_spans) > 0 and len(b_spans)%2==1:
                b_span = []
                ptr = 0
                #pdb.set_trace()
                while(ptr<=len(b_spans)-1):
                    try:
                        if input_ids[pi][b_spans[ptr+1]] - input_ids[pi][b_spans[ptr]] == 1:
                            b_span.append([b_spans[ptr], b_spans[ptr+1]])
                            ptr += 2
                        else:
                            ptr += 1
                    except IndexError as e:
                        ptr += 1 
                for bs in b_span:
                    b_span_.extend(bs)
                    if len(b_span_)%2 != 0:
                        print(b_spans)
                b_span_chunks = [b_span_[i:i+2] for i in range(0,len(b_span_),2)]
                b_mask = torch.zeros_like(input_ids[pi]).to(input_ids.device).scatter(0, torch.tensor(b_span_).to(input_ids.device), 1)
            else:
                b_span_ = []
                b_span_chunks = []
                b_mask = torch.zeros_like(input_ids[pi])
            htb_mask = torch.concat([h_mask.unsqueeze(0), b_mask.unsqueeze(0)], dim=0)
            htb_mask_list.append(htb_mask)
            htb_list_batch.append([h_span,b_span_chunks,sen_span])
        htb_mask_batch = torch.stack(htb_mask_list,dim=0)
        return htb_mask_batch, htb_list_batch 

