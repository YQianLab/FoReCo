
import math
import random
import logging
import numpy as np
from typing import Dict, List, Optional, Tuple
from numpy import pad
import torch
from torch import nn
from torch.nn import functional as F
from random import randint
from torch.cuda.amp import autocast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import nms, box_iou

from lib.regionprop import box_xyxy_clamp, box_merge


import warnings

# 忽略所有警告
warnings.filterwarnings("ignore")

import datetime
current_datetime = datetime.datetime.now()



TRAIN_ACTIVE_CLASS =10 #@20
TEST_ACTIVE_CLASS = True
#==============================================================================================================================
#ProtoConfProposalGenNet



class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred, target):
        p = torch.sigmoid(pred)
        pt = p * target + (1 - p) * (1 - target)
        focal_weight = self.alpha * target + (1 - self.alpha) * (1 - target)
        focal_weight *= (1 - pt).pow(self.gamma)
        loss = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        return (focal_weight * loss).mean()

class MultiDilatedConvGroup(nn.Module):
    def __init__(self, channels = 128, dilations = [1,2,4,6], ):
        super().__init__()

        self.group_convs = nn.ModuleList()
        m = channels//len(dilations)
        for i in range(len(dilations)):
            d = dilations[i]
            self.group_convs.append(nn.Sequential(
                nn.Conv2d(channels, m, kernel_size=3, stride=1, padding=d, dilation= d),
                nn.BatchNorm2d(m),
                nn.ReLU(),))
    def forward(self, x):
        outs = []
        for i in range(len(self.group_convs)):
            outs.append(self.group_convs[i](x))

        ret = torch.cat(outs,1)
        #ret = self.norm_conv(ret)
        return ret
        
class ProtoConfProposalGenNet(nn.Module):
    def __init__(self, anchor_ratios=[(1, 1), (2, 1), (1, 2)], scales=[8, 16, 32], scale_stride=14):
        super().__init__()
        
        self.anchor_ratios = anchor_ratios 
        self.scales = scales  
        self.scale_stride = scale_stride

        self.num_anchors = len(anchor_ratios) * len(scales)

        self.main_layers = nn.ModuleList()
        input_dim = 64
        hidden_dim = 256
        mid_channels = [128, 128, 128, 128, 128]
        self.proj = nn.Conv2d(input_dim, 128, kernel_size=1, stride=1,)
        
        for i in range(len(mid_channels)-1):

            self.main_layers.append(
                MultiDilatedConvGroup(mid_channels[i])
            )
        self.fc_bg_class = nn.Linear(530, 32)
        self.fc_active_class = nn.Linear(128, 32)

        self.obj_conv = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, self.num_anchors, 1)
        )

        self.reg_conv = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 4 * self.num_anchors, 1)  # [dx, dy, dw, dh]
        )

        self.focal_loss_fn = FocalLoss()

    def prepare_anchors(self, image_shape):
        H, W = image_shape
        
        shift_x = (torch.arange(W,) + 0.5) 
        shift_y = (torch.arange(H,) + 0.5)
        grid_y, grid_x = torch.meshgrid(shift_y, shift_x, indexing='ij')
        
        anchors = []
        for scale in self.scales:
            for ratio in self.anchor_ratios:
                anchor_w = scale * ratio[0]
                anchor_h = scale * ratio[1]
                anchors.append(torch.stack([
                    grid_x - anchor_w / 2,
                    grid_y - anchor_h / 2,
                    grid_x + anchor_w / 2,
                    grid_y + anchor_h / 2
                ], dim=-1)[...,None, :])
        anchors = torch.cat(anchors, dim=-2)  # [num_anchors, H, W, 4]
        return anchors

    def distance_embed(self, x, temperature = 10000, num_pos_feats = 32, scale=10.0):
        x = x[..., None]
        scale = 2 * math.pi * scale
        dim_t = torch.arange(num_pos_feats)
        dim_t = temperature ** (2 * torch.div(dim_t, 2, rounding_mode="floor") / num_pos_feats)
        sin_x = x * scale / dim_t.to(x.device)
        emb = torch.cat([sin_x[..., 0::2].sin(), sin_x[..., 1::2].cos()], dim=-1)
        return emb # [bs, n_dist, n_emb]
        

    def encode_gt_to_delta(self, anchor, gt_box):
    
        ax1, ay1, ax2, ay2 = anchor[..., 0], anchor[..., 1], anchor[..., 2], anchor[..., 3]
        gx1, gy1, gx2, gy2 = gt_box[..., 0], gt_box[..., 1], gt_box[..., 2], gt_box[..., 3]
    
        # --- 1. anchor: xyxy -> center + size ---
        aw = (ax2 - ax1).clamp(min=1e-6)
        ah = (ay2 - ay1).clamp(min=1e-6)
        axc = ax1 + 0.5 * aw
        ayc = ay1 + 0.5 * ah
    
        # --- 2. gt: xyxy -> center + size ---
        gw = (gx2 - gx1).clamp(min=1e-6)
        gh = (gy2 - gy1).clamp(min=1e-6)
        gxc = gx1 + 0.5 * gw
        gyc = gy1 + 0.5 * gh
    
        # --- 3. compute deltas ---
        dx = (gxc - axc) / aw
        dy = (gyc - ayc) / ah
        dw = torch.log(gw / aw)
        dh = torch.log(gh / ah)
    
        delta = torch.stack([dx, dy, dw, dh], dim=-1)
        return delta
    
    def apply_reg_to_anchor(self, box_reg, anchor):
        anchor = anchor.unsqueeze(0)
    
        ax1, ay1, ax2, ay2 = anchor[..., 0], anchor[..., 1], anchor[..., 2], anchor[..., 3]
        aw = ax2 - ax1
        ah = ay2 - ay1
        axc = ax1 + 0.5 * aw
        ayc = ay1 + 0.5 * ah
    
        # --- 2. 加上 box_reg 偏移 ---
        dx, dy, dw, dh = box_reg[..., 0], box_reg[..., 1], box_reg[..., 2], box_reg[..., 3]
    
        px = axc + dx * aw
        py = ayc + dy * ah
        pw = aw * torch.exp(dw)
        ph = ah * torch.exp(dh)
    
        # --- 3. 转回 xyxy ---
        x1 = px - pw * 0.5
        y1 = py - ph * 0.5
        x2 = px + pw * 0.5
        y2 = py + ph * 0.5
    
        pred_box = torch.stack([x1, y1, x2, y2], dim=-1)
        return pred_box
        
    def forward(self, patch_tokens, init_scores, bg_scores, image_shape, batched_inputs=None):
        N, H, W, num_classes = init_scores.shape
        device = init_scores.device
        
        if self.training:
            active_class = TRAIN_ACTIVE_CLASS
        else:
            active_class = TEST_ACTIVE_CLASS
        total_score = init_scores.flatten(1,2).mean(1)
        if active_class==True:
            active_class = total_score.shape[1]
        _, score_class_indices = torch.topk(total_score, k = active_class, dim = 1)

        if self.training:
            assert batched_inputs is not None
            batched_appear_classes = []
            for batch in range(N):
                gtinfo = batched_inputs[batch]
                appear_classes = gtinfo['instances'].gt_classes.unique()
                batched_appear_classes.append(appear_classes)
                for ac in appear_classes:
                    if ac not in score_class_indices[batch]:
                        score_class_indices[batch][1:] = score_class_indices[batch][:-1].clone()
                        score_class_indices[batch][0] = ac

        active_feats = torch.gather(init_scores, dim=3, index=score_class_indices.view(N, 1, 1, -1).expand(-1, H, W, -1)) 
        active_feats = active_feats.permute(0,3,1,2)
        active_feats = self.distance_embed(active_feats, num_pos_feats = 128)
        active_feats = self.fc_active_class(active_feats)
        
        bg_feats = self.fc_bg_class(bg_scores)
        bg_feats = bg_feats[:, None,...].expand(-1,active_class, -1, -1, -1)

        feats = torch.cat([active_feats, bg_feats], -1)
        feats = feats.flatten(0,1).permute(0,3,1,2)

        feats = self.proj(feats)
        for i in range(len(self.main_layers)):
            feats = self.main_layers[i](feats)

        obj_score = self.obj_conv(feats)
        bbox_reg = self.reg_conv(feats)
        
        # Generate anchors
        anchors = self.prepare_anchors((H, W)).to(device)
        anchors = anchors.reshape(-1, 4)
        #print(obj_score.shape, H, W,self.num_anchors)

        obj_score = obj_score.permute(0,2,3,1).reshape(-1, H*W, self.num_anchors)
        bbox_reg = bbox_reg.permute(0,2,3,1).reshape(-1, H*W, self.num_anchors, 4)
        #pred_boxes = self.apply_reg_to_anchor(bbox_reg, anchors) * self.scale_stride
        obj_score = obj_score.reshape(N, active_class, H*W*self.num_anchors)
        
        bbox_reg = bbox_reg.reshape(N *  active_class, H*W*self.num_anchors,4)
        
        pred_boxes = self.apply_reg_to_anchor(bbox_reg, anchors)
        bbox_reg = bbox_reg.reshape(N,  active_class, H*W*self.num_anchors,4)
        pred_boxes = pred_boxes.reshape(N,  active_class, H*W*self.num_anchors,4)

        
        

        if self.training:
            obj_target = torch.ones_like(obj_score,device = device) * -1
            reg_target = torch.zeros_like(bbox_reg,device = device)
            sample_idxs = []
            reg_sample_idxs = []

            for batch in range(N):
                gts = torch.cat([batched_inputs[batch]['instances'].gt_classes[:, None],
                          batched_inputs[batch]['instances'].gt_boxes.tensor],-1).to(device)
                
                for i, clx in enumerate(score_class_indices[batch]):
                    clx_gts = gts[gts[:,0]==clx]
                    if clx_gts.shape[0]>0:
                        #print(anchors.shape, clx_gts.shape)
                        match_iou = box_iou(anchors, clx_gts[:, 1:]/self.scale_stride)
                        #print("s", obj_target[batch, i].shape)
                        max_anchor_value, _= match_iou.max(-1)
                        #print(max_anchor_value)
                        lim_index = torch.where(max_anchor_value<0.3)
                        obj_target[batch,i][lim_index] = 0
                        
                        
                        lim_index = torch.where(max_anchor_value>0.7)
                        obj_target[batch,i][lim_index] = 1

                        lim_anchors = anchors[lim_index]
                        lim_gts = clx_gts[:,1:][_[max_anchor_value>0.7]]/self.scale_stride
                        lim_delta = self.encode_gt_to_delta(lim_anchors, lim_gts, )
                        
                        reg_target[batch,i][lim_index] = lim_delta
                        #print(lim_delta)
                        
                        max_gt_value, lim_index = match_iou.max(0)
                        obj_target[batch,i][lim_index] = 1
                        
                        lim_anchors = anchors[lim_index]
                        lim_gts = clx_gts[:,1:]/self.scale_stride
                        lim_delta = self.encode_gt_to_delta(lim_anchors, lim_gts, )
                        #print(lim_delta)
                        
                        reg_target[batch,i][lim_index] = lim_delta
                        


                pos_idx = torch.where(obj_target[batch]==1)
                ii = torch.randperm(len(pos_idx[0]))
                pos_idx = [pos_idx[0][ii][:128], pos_idx[1][ii][:128]]
                num_positive = len(pos_idx[0])
                num_negtive = 256-num_positive
                neg_idx = torch.where(obj_target[batch]==0)
                ii = torch.randperm(len(neg_idx[0]))
                neg_idx = [neg_idx[0][ii][:num_negtive], neg_idx[1][ii][:num_negtive]]
                
                index= torch.ones(pos_idx[0].shape[0]+neg_idx[0].shape[0])* batch
                sample_idxs.append([index.long(), torch.cat([pos_idx[0],neg_idx[0]],0), torch.cat([pos_idx[1],neg_idx[1]],0)])

                index= torch.ones(pos_idx[0].shape[0])* batch
                reg_sample_idxs.append([index.long(), pos_idx[0], pos_idx[1]])
                

            sample_idxs = [
                torch.cat([sample_idxs[ba][0] for ba in range(len(sample_idxs))] , 0),
                torch.cat([sample_idxs[ba][1] for ba in range(len(sample_idxs))] , 0),
                torch.cat([sample_idxs[ba][2] for ba in range(len(sample_idxs))] , 0),
            ]
            reg_sample_idxs = [
                torch.cat([reg_sample_idxs[ba][0] for ba in range(len(reg_sample_idxs))] , 0),
                torch.cat([reg_sample_idxs[ba][1] for ba in range(len(reg_sample_idxs))] , 0),
                torch.cat([reg_sample_idxs[ba][2] for ba in range(len(reg_sample_idxs))] , 0),
            ]

            sample_obj_target = obj_target[sample_idxs]
            sample_obj_score = obj_score[sample_idxs]

            sample_reg_target = reg_target[reg_sample_idxs]
            sample_reg = bbox_reg[reg_sample_idxs]

            obj_loss = self.focal_loss_fn(sample_obj_score, sample_obj_target)

            if sample_reg.shape[0] > 0:
                reg_loss = F.l1_loss(sample_reg, sample_reg_target)
            else: 
                reg_loss =  F.l1_loss(bbox_reg,reg_target) * torch.tensor(0.0, device=device)

        candidates = []
        final_boxes = pred_boxes * self.scale_stride
        obj_score = torch.sigmoid(obj_score)
       
        for batch in range(N):
            all_boxes = []
            all_scores = []
            for i in range(active_class):
                boxes = final_boxes[batch, i]
                scores = obj_score[batch, i]

                
                #_, idx = torch.topk(scores, 2000, dim=0)
                #cn = int(scores[idx].mean().item() * 1000)
                _, idx = torch.topk(scores, 2000, dim=0)
                cn = int(scores[idx].mean().item() * 1000)
                if cn<100: cn = 100

                _, idx2 = torch.topk(scores, cn, dim=0)
                all_boxes.append(boxes[idx2])
                all_scores.append(scores[idx2])
                
            
            all_boxes = torch.cat(all_boxes,0)
            all_scores = torch.cat(all_scores,0)
            
            keep = nms(all_boxes, all_scores, 0.95)
            #keep = keep[torch.randperm(keep.shape[0])]

            all_scores = all_scores[keep]
            all_boxes = all_boxes[keep]
            
            prob = all_scores / all_scores.sum() 
            
            if len(prob)>800:
                idx = torch.multinomial(prob, 800, replacement=False)
                all_boxes = all_boxes[idx]
            batch_index = torch.full((len(all_boxes), 1), fill_value=float(batch)).to(device)
            all_boxes = torch.cat([batch_index, all_boxes], 1)
            candidates.append(all_boxes)
        candidates = torch.cat(candidates, 0)
        
        if not self.training:
            return candidates
        else:
            return obj_loss, reg_loss, candidates
   

