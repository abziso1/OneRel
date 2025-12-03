from torch.utils.data import DataLoader, Dataset
import json
import os
import torch
from utils import get_tokenizer
import numpy as np
from random import choice

tokenizer = get_tokenizer('pre_trained_bert/vocab.txt')
tag_file = 'data/tag.txt'

def find_head_idx(source, target):
    target_len = len(target)
    for i in range(len(source)):
        if source[i: i + target_len] == target:
            return i
    return -1

class REDataset(Dataset):
    def __init__(self, config, prefix, is_test, tokenizer):
        self.config = config
        self.prefix = prefix
        self.is_test = is_test
        self.tokenizer = tokenizer

        if self.config.debug:
            self.json_data = json.load(open(os.path.join(self.config.data_path, prefix + '.json')))[:12]
        else:
            self.json_data = json.load(open(os.path.join(self.config.data_path, prefix + '.json')))
        self.rel2id = json.load(open(os.path.join(self.config.data_path, 'rel2id.json')))[1]
        self.tag2id = json.load(open('data/tag2id.json'))[1]

    def __len__(self):
        return len(self.json_data)

    # 这里假设ins_json_data的数据如下：
    # {
    #     "text": "She is a daughter of Carole and R. Sheldon Scherer of Plandome , N.Y. Her father is a first vice president in the private client group at Merrill Lynch in New York The bridegroom , 34 , is a managing director and investment banker at Citigroup in New York .",
    #     "triple_list": [
    #         [
    #             "New York",
    #             "/location/location/contains",
    #             "Plandome"
    #         ]
    #     ]
    # }
    def __getitem__(self, idx):
        # 获取索引为idx的数据项
        ins_json_data = self.json_data[idx]
        text = ins_json_data['text']
        # 限制文本长度
        text = ' '.join(text.split()[:self.config.max_len])
        # 使用BERT分词器进行分词
        tokens = self.tokenizer.tokenize(text)

        # 确保不超过BERT最大长度限制
        if len(tokens) > self.config.bert_max_len:
            tokens = tokens[: self.config.bert_max_len]
        text_len = len(tokens)

        if not self.is_test:
            # 创建主体到关系-客体映射字典
            s2ro_map = {}
            for triple in ins_json_data['triple_list']:
                # 对三元组中的实体进行分词处理
                triple = (
                    self.tokenizer.tokenize(triple[0])[1:-1],   # "New York" -> ['New', 'York']
                    triple[1],                                  # "/location/location/contains"
                    self.tokenizer.tokenize(triple[2])[1:-1]    # "Plandome" -> ['Plandome']
                )
                # triple = (['New', 'York'], "/location/location/contains", ['Plandome'])
                # 查找主体和客体在分词序列中的位置
                sub_head_idx = find_head_idx(tokens, triple[0])  # 查找['New', 'York']在tokens中的位置
                obj_head_idx = find_head_idx(tokens, triple[2])  # 查找['Plandome']在tokens中的位置
                # 如果找到实体位置
                # 假设找到的位置：
                # sub_head_idx = 33 (tokens中'New'的位置)
                # obj_head_idx = 12 (tokens中'Plandome'的位置)
                if sub_head_idx != -1 and obj_head_idx != -1:
                    sub = (sub_head_idx, sub_head_idx + len(triple[0]) - 1)
                    # sub = (33, 33 + 2 - 1) = (33, 34) 表示"New York"在tokens中的位置
                    if sub not in s2ro_map:
                        s2ro_map[sub] = []
                    # 存储客体位置和关系ID
                    s2ro_map[sub].append((
                        obj_head_idx, 
                        obj_head_idx + len(triple[2]) - 1, 
                        self.rel2id[triple[1]] # 从rel2id.json中获取关系ID
                    ))

            # s2ro_map[(33, 34)] = [(12, 12, 10)]
            # key：[主体开始位置，主体结束位置]， value = [客体开始位置，客体结束位置，关系ID]
            if s2ro_map:
                token_ids, segment_ids = self.tokenizer.encode(first=text)
                masks = segment_ids
                if len(token_ids) > text_len:
                    token_ids = token_ids[:text_len]
                    masks = masks[:text_len]
                mask_length = len(masks)
                token_ids = np.array(token_ids)
                masks = np.array(masks) + 1
                loss_masks = np.ones((mask_length, mask_length))
                # 按照论文创建一个矩阵[关系种类][主体个数][客体个数]
                triple_matrix = np.zeros((self.config.rel_num, text_len, text_len))
                # 三元组标注
                for s in s2ro_map:
                    # 主体开始的位置
                    sub_head = s[0] # 33 -> New
                    # 主体结束的位置
                    sub_tail = s[1] # 34 -> York
                    for ro in s2ro_map.get((sub_head, sub_tail), []):
                        obj_head, obj_tail, relation = ro
                        # obj_head = 12, obj_tail = 12，relation = 10
                        triple_matrix[relation][sub_head][obj_head] = self.tag2id['HB-TB']
                        triple_matrix[relation][sub_head][obj_tail] = self.tag2id['HB-TE']
                        triple_matrix[relation][sub_tail][obj_tail] = self.tag2id['HE-TE']
                
                # return (
                #     token_ids,          # BERT token IDs
                #     masks,              # 注意力掩码
                #     loss_masks,         # 损失计算掩码
                #     text_len,           # 文本长度
                #     triple_matrix,      # 三元组标注矩阵
                #     ins_json_data['triple_list'],  # 原始三元组列表
                #     tokens              # 分词结果
                # ) 
                return token_ids, masks, loss_masks, text_len, triple_matrix, ins_json_data['triple_list'], tokens
            else:
                return None

        else:
            token_ids, masks = self.tokenizer.encode(first=text)
            if len(token_ids) > text_len:
                token_ids = token_ids[:text_len]
                masks = masks[:text_len]
            token_ids = np.array(token_ids)
            masks = np.array(masks) + 1
            mask_length = len(masks)
            loss_masks = np.array(masks) + 1
            triple_matrix = np.zeros((self.config.rel_num, text_len, text_len))
            return token_ids, masks, loss_masks, text_len, triple_matrix, ins_json_data['triple_list'], tokens

def re_collate_fn(batch):
    batch = list(filter(lambda x: x is not None, batch))
    batch.sort(key=lambda x: x[3], reverse=True)
    
    token_ids, masks, loss_masks, text_len, triple_matrix, triples, tokens = zip(*batch)
    cur_batch_len = len(batch)
    max_text_len = max(text_len)
    batch_token_ids = torch.LongTensor(cur_batch_len, max_text_len).zero_()
    batch_masks = torch.LongTensor(cur_batch_len, max_text_len).zero_()
    batch_loss_masks = torch.LongTensor(cur_batch_len, 1, max_text_len, max_text_len).zero_()
    # if use WebNLG_star, modify 24 to 171
    batch_triple_matrix = torch.LongTensor(cur_batch_len, 24, max_text_len, max_text_len).zero_()

    for i in range(cur_batch_len):
        batch_token_ids[i, :text_len[i]].copy_(torch.from_numpy(token_ids[i]))
        batch_masks[i, :text_len[i]].copy_(torch.from_numpy(masks[i]))
        batch_loss_masks[i, 0, :text_len[i], :text_len[i]].copy_(torch.from_numpy(loss_masks[i]))
        batch_triple_matrix[i, :, :text_len[i], :text_len[i]].copy_(torch.from_numpy(triple_matrix[i]))

    return {'token_ids': batch_token_ids,
            'mask': batch_masks,
            'loss_mask': batch_loss_masks,
            'triple_matrix': batch_triple_matrix,
            'triples': triples,
            'tokens': tokens}

def get_loader(config, prefix, is_test=False, num_workers=0, collate_fn=re_collate_fn):
    dataset = REDataset(config, prefix, is_test, tokenizer)
    if not is_test:
        data_loader = DataLoader(dataset=dataset,
                                 batch_size=config.batch_size,
                                 shuffle=True,
                                 pin_memory=True,
                                 num_workers=num_workers,
                                 collate_fn=collate_fn)
    else:
        data_loader = DataLoader(dataset=dataset,
                                 batch_size=1,
                                 shuffle=False,
                                 pin_memory=True,
                                 num_workers=num_workers,
                                 collate_fn=collate_fn)
    return data_loader

class DataPreFetcher(object):
    def __init__(self, loader):
        self.loader = iter(loader)
        # Determine device type for preloading
        if torch.backends.mps.is_available():
            self.device_type = "mps"
            self.stream = None  # MPS doesn't support streams like CUDA
        elif torch.cuda.is_available():
            self.device_type = "cuda"
            self.stream = torch.cuda.Stream()
        else:
            self.device_type = "cpu"
            self.stream = None
        self.preload()

    def preload(self):
        try:
            self.next_data = next(self.loader)
        except StopIteration:
            self.next_data = None
            return
            
        if self.device_type == "cuda":
            with torch.cuda.stream(self.stream):
                for k, v in self.next_data.items():
                    if isinstance(v, torch.Tensor):
                        self.next_data[k] = self.next_data[k].cuda(non_blocking=True)
        elif self.device_type == "mps":
            # MPS doesn't support streams, but we can still move tensors
            for k, v in self.next_data.items():
                if isinstance(v, torch.Tensor):
                    self.next_data[k] = self.next_data[k].to("mps", non_blocking=True)

    def next(self):
        if self.device_type == "cuda":
            torch.cuda.current_stream().wait_stream(self.stream)
        data = self.next_data
        self.preload()
        return data