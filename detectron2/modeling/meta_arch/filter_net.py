import matplotlib.pyplot as plt
import numpy as np
import torch
import cv2 as cv
from detectron2.structures import ImageList, Instances, Boxes
import  torch.nn.functional as F
import torch
from typing import Union, Sequence
import math
from torch import nn


#candidates注册代码

def box_cxcywh_to_xyxy(bbox) -> torch.Tensor:
    cx, cy, w, h = bbox.unbind(-1)
    new_bbox = [(cx - 0.5 * w), (cy - 0.5 * h), (cx + 0.5 * w), (cy + 0.5 * h)]
    return torch.stack(new_bbox, dim=-1)


def box_xyxy_to_cxcywh(bbox) -> torch.Tensor:
    x0, y0, x1, y1 = bbox.unbind(-1)
    new_bbox = [(x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0), (y1 - y0)]
    return torch.stack(new_bbox, dim=-1)
    
def prepare_noisy_boxes(num, image_shape):
    
    H, W = image_shape[2:]
    H, W = float(H), float(W)
    noisy_boxes = torch.rand((num,4), dtype=torch.float32) 
    
    noisy_boxes[:, 0] = noisy_boxes[:, 0] * W 
    noisy_boxes[:, 2] = noisy_boxes[:, 2] * W 
    noisy_boxes[:, 1] = noisy_boxes[:, 1] * H 
    noisy_boxes[:, 3] = noisy_boxes[:, 3] * H 
    
    noisy_boxes = box_cxcywh_to_xyxy(noisy_boxes)

    
    noisy_boxes[:, 0].clamp_(min=0.0, max=W)
    noisy_boxes[:, 2].clamp_(min=0.0, max=W)
    noisy_boxes[:, 1].clamp_(min=0.0, max=H)
    noisy_boxes[:, 3].clamp_(min=0.0, max=H)

    return noisy_boxes
    
def generate_candidates_from_gt(gtboxes, scale_range=(1.5, 3.0), aspect_jitter=0.1, device=None):
    if device is None:
        device = gtboxes.device if isinstance(gtboxes, torch.Tensor) else torch.device('cpu')

    gtboxes = torch.as_tensor(gtboxes, dtype=torch.float32, device=device)
    assert gtboxes.ndim == 2 and gtboxes.shape[1] == 4

    N = gtboxes.size(0)

    gt_w = gtboxes[:, 2] - gtboxes[:, 0]
    gt_h = gtboxes[:, 3] - gtboxes[:, 1]
    gt_cx = (gtboxes[:, 0] + gtboxes[:, 2]) / 2
    gt_cy = (gtboxes[:, 1] + gtboxes[:, 3]) / 2

    # 整体放大比例：标量范围，可以直接用 uniform_(float,float)
    min_s, max_s = float(scale_range[0]), float(scale_range[1])
    scales = torch.empty(N, device=device).uniform_(min_s, max_s)

    # 宽高方向的微扰系数（逐样本）
    low = 1.0 - float(aspect_jitter)
    high = 1.0 + float(aspect_jitter)
    rand_w_scale = torch.empty(N, device=device).uniform_(low, high)
    rand_h_scale = torch.empty(N, device=device).uniform_(low, high)

    cand_w = gt_w * scales * rand_w_scale
    cand_h = gt_h * scales * rand_h_scale

    # 计算最大允许偏移量（保证 gt 完全在 candidate 内）
    max_dx = (cand_w - gt_w) / 2  # [N]
    max_dy = (cand_h - gt_h) / 2  # [N]

    # 生成每个样本在 [-1,1] 的随机数，再乘以 max_dx/max_dy 得到逐样本偏移
    dx = (torch.rand(N, device=device) * 2.0 - 1.0) * max_dx
    dy = (torch.rand(N, device=device) * 2.0 - 1.0) * max_dy

    cand_cx = gt_cx + dx
    cand_cy = gt_cy + dy

    x1 = cand_cx - cand_w / 2
    y1 = cand_cy - cand_h / 2
    x2 = cand_cx + cand_w / 2
    y2 = cand_cy + cand_h / 2

    candidates = torch.stack([x1, y1, x2, y2], dim=1)
    return candidates


def generate_candidates( gt_instances, image_shape, num_classes = 60,num_out = 128):
    
    batch_candidates = []
    for batch, targets_per_image in enumerate(gt_instances):
        gt_boxes = targets_per_image.gt_boxes.tensor
        gt_classes = targets_per_image.gt_classes
        noisegts = generate_candidates_from_gt(gt_boxes)
            
            
        candidates = prepare_noisy_boxes(num_out-noisegts.shape[0], image_shape)
        candidates = candidates.to(gt_boxes.device)
        candidates = torch.cat([noisegts, candidates], 0)

        
        batch_index = torch.full((len(candidates), 1), fill_value=float(batch)).to(candidates.device) 

        batch_candidates.append(torch.cat([batch_index, candidates], dim=1))
        
    batch_candidates = torch.cat(batch_candidates,0)
        
    return  batch_candidates

def iou_match(gt_tensors, candidates):
    # 分解输入
    gt_batch, gt_label, gt_x1, gt_y1, gt_x2, gt_y2 = gt_tensors.T
    cand_batch, cand_x1, cand_y1, cand_x2, cand_y2 = candidates.T

    # 扩展维度方便广播: [M,1] vs [1,N]
    cand_x1, cand_y1, cand_x2, cand_y2 = cand_x1[:, None], cand_y1[:, None], cand_x2[:, None], cand_y2[:, None]
    gt_x1, gt_y1, gt_x2, gt_y2 = gt_x1[None, :], gt_y1[None, :], gt_x2[None, :], gt_y2[None, :]

    # batch 匹配掩码 (True 表示同一 batch)
    same_batch = cand_batch[:, None] == gt_batch[None, :]

    # 计算交集区域
    inter_x1 = torch.maximum(cand_x1, gt_x1)
    inter_y1 = torch.maximum(cand_y1, gt_y1)
    inter_x2 = torch.minimum(cand_x2, gt_x2)
    inter_y2 = torch.minimum(cand_y2, gt_y2)
    inter_w = (inter_x2 - inter_x1).clamp(min=0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0)
    inter_area = inter_w * inter_h

    # 计算各自面积
    area_cand = (cand_x2 - cand_x1) * (cand_y2 - cand_y1)
    area_gt = (gt_x2 - gt_x1) * (gt_y2 - gt_y1)

    # IoU
    union = area_cand + area_gt - inter_area
    iou = inter_area / (union + 1e-7)

    # 对不同 batch 的框屏蔽掉
    iou = iou * same_batch  # 不同 batch 的 iou=0

    # 找到每个 candidate 的最大 IoU 及对应 gt 索引
    max_iou, max_idx = iou.max(dim=1)

    return max_iou, max_idx



def mydistance_embed(x, temperature = 10000, num_pos_feats = 128, scale=10.0):
    # x: [bs, n_dist]
    x = x[..., None]
    scale = 2 * math.pi * scale
    dim_t = torch.arange(num_pos_feats)
    dim_t = temperature ** (2 * torch.div(dim_t, 2, rounding_mode="floor") / num_pos_feats)
    sin_x = x * scale / dim_t.to(x.device)
    emb = torch.stack((sin_x[:, :, 0::2].sin(), sin_x[:, :, 1::2].cos()), dim=3).flatten(2)
    return emb # [bs, n_dist, n_emb]


def interpolate(seq, T, mode='linear', force=False):
    # seq: B x C x L
    if (seq.shape[-1] < T) or force:
        return F.interpolate(seq, T, mode=mode) 
    else:
    #     # assume is sorted ascending order
        return seq[:, :, -T:]
        
import torch

def real_in_candidate(cands, gts):
    """
    cands: [N, 4] -> (x1, y1, x2, y2)
    gts: [M, 4] -> (x1, y1, x2, y2)

    返回:
      inside_mask: [N, M] bool 矩阵，表示哪些gt在对应cand中满足条件
      inside_indices: list[tensor]，每个cand对应的符合条件gt索引
    """
    N, M = cands.shape[0], gts.shape[0]

    # 扩展维度
    c_x1, c_y1, c_x2, c_y2 = cands[:, None, 0], cands[:, None, 1], cands[:, None, 2], cands[:, None, 3]
    g_x1, g_y1, g_x2, g_y2 = gts[None, :, 0], gts[None, :, 1], gts[None, :, 2], gts[None, :, 3]

    # ---- 计算交集 ----
    inter_x1 = torch.maximum(c_x1, g_x1)
    inter_y1 = torch.maximum(c_y1, g_y1)
    inter_x2 = torch.minimum(c_x2, g_x2)
    inter_y2 = torch.minimum(c_y2, g_y2)

    inter_w = torch.clamp(inter_x2 - inter_x1, min=0)
    inter_h = torch.clamp(inter_y2 - inter_y1, min=0)
    inter_area = inter_w * inter_h  # [N, M]

    # ---- 真实框面积 ----
    gt_area = (g_x2 - g_x1) * (g_y2 - g_y1)  # [1, M]

    # ---- 候选框单元面积 ----
    cell_w = (c_x2 - c_x1) / 7
    cell_h = (c_y2 - c_y1) / 7
    cell_area = cell_w * cell_h  # [N, 1]

    # ---- 条件 ----
    cond_overlap_ratio = inter_area > (0.5 * gt_area)        # 占比超过一半
    cond_overlap_size  = inter_area >= (4 * cell_area)       # 重叠面积≥4个最小单元面积

    inside_mask = cond_overlap_ratio & cond_overlap_size

    # ---- 收集符合条件的真实框索引 ----
    inside_indices = [torch.nonzero(inside_mask[i], as_tuple=False).squeeze(1) for i in range(N)]

    return inside_mask, inside_indices

def assign_embeddings(x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
    """
    为输入x的每一行，根据最常出现的值映射到emb中的可学习参数。
    最常出现的10个值各随机分配emb[0-9]，其余的统一分配emb[10]。
    
    Args:
        x: [B, 49] int tensor
        emb: [11, 1024] trainable embedding parameter
    Returns:
        out: [B, 49, 1024]
    """
    B = x.size(0)
    idx_map = torch.zeros_like(x, dtype=torch.long)

    for i in range(B):
        row = x[i]
        vals, counts = torch.unique(row, return_counts=True)
        topk = vals[torch.topk(counts, k=min(10, len(vals))).indices]

        rand_idx = torch.randperm(10)
        mapping = {int(v.item()): int(rand_idx[j].item()) for j, v in enumerate(topk)}

        idx_row = torch.full_like(row, 10, dtype=torch.long)
        for v, idx in mapping.items():
            idx_row[row == v] = idx

        idx_map[i] = idx_row

    return emb[idx_map]

    
class FilterNet(nn.Module):
    def __init__(self, ):
        super().__init__()
        self.fc_back_class = nn.Linear(530, 128)
        self.fc_roi_class = nn.Linear(1024, 128)
        
        self.roialign_size = 7
        self.tk = 1
        self.fc_intra_class = nn.Conv2d(256, 256, kernel_size=1, stride=1, padding=0)

        self.vector = nn.Parameter(torch.randn(11, 128))
        
        

        input_dim=512
        hidden_dim = 256

        self.main_layers = nn.ModuleList()
        self.dropout = nn.Dropout(p=0.2)
        

        for i in range(5):
            channels = input_dim if i == 0 else hidden_dim
            self.main_layers.append(nn.Sequential(
                nn.Conv2d(channels, hidden_dim, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU(),
            ))
        self.fc_out = nn.Linear(256, 1)

        self.criterion = nn.BCELoss()

    #候选框。
    def forward(self,candidates, patch_tokens, cls_tokens, bg_tokens, gts=None, roi_align = None):

        num_classes = len(cls_tokens)
        
        bs = candidates.shape[0]
        roi_features = roi_align(patch_tokens, candidates)
        roi_features = roi_features.flatten(2) 
        roi_bs = len(roi_features)
        
        device = cls_tokens.device

        feats = roi_features.transpose(-2, -1) @ cls_tokens.T
        topk_class_indices = torch.topk(feats, self.tk, dim=-1).indices

        intra_feats = torch.gather(feats, 2, topk_class_indices)
        intra_dist_emb = mydistance_embed(intra_feats.flatten(0, 1), num_pos_feats=128)
        intra_dist_emb = intra_dist_emb.squeeze(1)
        #print(topk_class_indices.shape)
        
        vec_emb = assign_embeddings(topk_class_indices.squeeze(-1), self.vector)
        vec_emb = vec_emb.reshape(bs, self.roialign_size, self.roialign_size, -1).permute(0,3,1,2)
        intra_dist_emb = intra_dist_emb.reshape(bs, self.roialign_size, self.roialign_size, -1).permute(0,3,1,2)

        intra_dist_emb = torch.cat([intra_dist_emb, vec_emb], 1)
        intra_dist_emb = self.fc_intra_class(intra_dist_emb)
        
        #print(intra_dist_emb.shape)

        bg_feats = roi_features.transpose(-2, -1) @ bg_tokens.T 
        bg_dist_emb = self.fc_back_class(bg_feats) # N x spatial x emb
        bg_dist_emb = bg_dist_emb.permute(0, 2, 1).reshape(bs, -1, self.roialign_size, self.roialign_size)#这个

        roi_features_emb = self.fc_roi_class(roi_features.permute(0,2,1))
        roi_features_emb = roi_features_emb.permute(0, 2, 1).reshape(bs, -1, self.roialign_size, self.roialign_size)#这个

        roi_bg_emb = torch.cat([roi_features_emb, bg_dist_emb],1)
        #print(roi_bg_emb.shape)
        per_features = torch.cat([intra_dist_emb, roi_bg_emb],1)
        #print("per_inputs", per_features.shape)

        for i in range(len(self.main_layers)):
            per_features = self.main_layers[i](per_features)
        latent = per_features.sum(dim=[2, 3])
        latent = self.dropout(latent)
        #print(latent.shape)
        #print(inter_dist_emb.shape, intra_dist_emb.shape, roi_bg_emb.shape, per_dy_input.shape)
        
        out_obj = self.fc_out(latent)
        #print(out_obj.shape)
        
        
        #print( intra_dist_emb.shape, candidates.shape)
        #print( intra_dist_emb[0].shape, candidates[0])
        #return candidates[0], intra_dist_emb[0]
        if self.training:    
            target_num = []
            batched_insides = []
            for i in range(len(gts)):
                cands = candidates[candidates[...,0]==i][:,1:]
                gt_tensor = gts[i].gt_boxes.tensor
                
                inside_mask, inside_indices = real_in_candidate(cands, gt_tensor)
                batched_insides += inside_indices
                target_num += [[len(ii)] for ii in inside_indices]

            target_num = torch.tensor(target_num)
            target_obj = target_num>0
            
            target_obj = target_obj.float().to(out_obj.device)
            out_obj = torch.sigmoid(out_obj)
            
            
            #print(out_obj.shape, target_obj.shape)
            loss = self.criterion(out_obj, target_obj)
            #print(loss)
            return loss


