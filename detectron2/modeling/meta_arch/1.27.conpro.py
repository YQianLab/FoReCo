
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




USE_MSRCM = True
USE_PCPG = True
USE_RPN= False
TRAIN_ACTIVE_CLASS = 5#@20
TEST_ACTIVE_CLASS = True

ER = 4
MER = 1.5


#修改
xt_layer_dim = 256 #512
pj_dim=2048
erf_dim=256 #512

log = f"{current_datetime}: USE_MSRCM:{USE_MSRCM} USE_PCPG:{USE_PCPG} USE_RPN:{USE_RPN} TRAIN_ACTIVE_CLASS:{TRAIN_ACTIVE_CLASS}"+ \
                                        f" TEST_ACTIVE_CLASS:{TEST_ACTIVE_CLASS}"
with open("use.txt",'w') as f: f.write(log)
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
        
    def forward(self, init_scores, bg_scores, image_shape, batched_inputs=None):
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
   



#========================================================================================

class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
    
    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings
        
class SuppportRegionNet(nn.Module):
    def __init__(self, input_dim, hidden_dim, has_input_mask=False, num_layers=3, dropout=0.5, 
                mask_temperature=0.1 # embedding | class
    ):
        super().__init__()
        self.has_input_mask = has_input_mask
        start_mask_dim = 1 if has_input_mask else 0
        self.mask_temperature = mask_temperature
    
        self.main_layers = nn.ModuleList()
        self.mask_layers = nn.ModuleList()
            
        self.dropout = nn.Dropout(p=dropout)
        self.num_layers = num_layers
    
        for i in range(num_layers):
            channels = input_dim if i == 0 else hidden_dim
            self.main_layers.append(nn.Sequential(
                nn.Conv2d(channels + start_mask_dim, hidden_dim, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU(),
            ))
    
            self.mask_layers.append(nn.Conv2d(hidden_dim, 1, kernel_size=3, stride=1, padding=1))
            start_mask_dim += 1
    
    
        #改==============================================
        self.xt_layer = nn.Sequential(
            
            
                    nn.Conv2d(input_dim, xt_layer_dim, kernel_size=3, stride=1, padding=1),
                    nn.BatchNorm2d(xt_layer_dim),
                    nn.ReLU(),
            
                    nn.Conv2d(xt_layer_dim, xt_layer_dim, kernel_size=3, stride=1, padding=1),
                    nn.BatchNorm2d(xt_layer_dim),
            
                    nn.ReLU(),
                    nn.Conv2d(xt_layer_dim, xt_layer_dim, kernel_size=3, stride=1, padding=1),
            
                    nn.BatchNorm2d(xt_layer_dim),
                    nn.ReLU(),
                    nn.Conv2d(xt_layer_dim, xt_layer_dim, kernel_size=1, stride=1, padding=0),

        )
        
        self.pj_xt =  nn.Sequential(
            nn.Linear(xt_layer_dim + xt_layer_dim, pj_dim),
            nn.LayerNorm(pj_dim),
            nn.ReLU(),
            nn.Linear(pj_dim, pj_dim),
            nn.LayerNorm(pj_dim),
            nn.ReLU(),
            nn.Linear(pj_dim, pj_dim),
            nn.LayerNorm(pj_dim),
            nn.ReLU(),
            nn.Linear(pj_dim, xt_layer_dim),
        )
        
        self.pj_latent = nn.Sequential(
                    nn.Linear(xt_layer_dim  + xt_layer_dim, pj_dim),
                    nn.LayerNorm(pj_dim),
                    nn.ReLU(),
                    nn.Linear(pj_dim, pj_dim),
                    nn.LayerNorm(pj_dim),
                    nn.Linear(pj_dim, 512),
        )
            
        self.class_xt = nn.Linear(512, 1)
    
        self.block_time_mlp = nn.ModuleList([
                nn.Sequential(nn.SiLU(), nn.Linear(512 * 4, input_dim * 2)),
                nn.Sequential(nn.SiLU(), nn.Linear(512 * 4, 512)),
                nn.Sequential(nn.SiLU(), nn.Linear(512 * 4, 512)),
        ])
    
                
    
                
        #====================================================================
        # more proj for regression
        self.class_proj = nn.Linear(hidden_dim, 1)
    
    def forward(self, x_embedding, xt, t_emb, num_actives = 1, mask=None):
        masks = []
        if self.has_input_mask:
                assert mask is not None 
                masks.append(mask.float())
            
        outputs = []
        embedding = x_embedding
            
        for i in range(self.num_layers):
            scale_shift  = self.block_time_mlp[i](t_emb)
            _,emb_size = scale_shift.shape
            scale_shift = scale_shift[:, None, :].expand(-1,num_actives,-1).reshape(-1, emb_size)
            scale_shift  = scale_shift[:, :, None, None].expand(-1,-1,embedding.shape[2],embedding.shape[3])
            scale, shift = scale_shift .chunk(2, dim=1)
            embedding = embedding * (scale + 1) + shift
                    
            if len(masks) > 0:
                embedding = torch.cat([embedding,] + masks, dim=1)
            embedding = self.main_layers[i](embedding)
    
            # merge2 (bad)
            # embedding = self.dropout(embedding)
    
            mask_logits = self.mask_layers[i](embedding) / self.mask_temperature
            mask_weights = mask_logits.sigmoid()
            masks.insert(0, mask_weights) 
    
            out = {}
    
            # -------- classification -------- #
            mask_weights = mask_weights / mask_weights.sum(dim=[2, 3], keepdim=True)
            latent = (embedding * mask_weights).sum(dim=[2, 3])
                
            # dropout
            latent = self.dropout(latent)
                
            out['class'] = self.class_proj(latent)
            outputs.append(out)
            
        results = [o['class'] for o in outputs]
    
    
        sub_out = self.xt_layer(x_embedding)
        sub_out = sub_out.sum(dim=[2, 3])
        xt_latent = torch.cat([sub_out,xt],-1)
        xt_latent = xt + self.pj_xt(xt_latent)
        latent = torch.cat([latent, xt_latent],-1)
        latent = self.pj_latent(latent)
        latent_dropout = self.dropout(latent)
        xt_cls = self.class_xt(latent)
        results.append(xt_cls)
               
        if not self.training:
            results = results[-1]
        return results, latent
    
def box_cxcywh_to_xyxy(bbox) -> torch.Tensor:
    cx, cy, w, h = bbox.unbind(-1)
    new_bbox = [(cx - 0.5 * w), (cy - 0.5 * h), (cx + 0.5 * w), (cy + 0.5 * h)]
    return torch.stack(new_bbox, dim=-1)


def box_xyxy_to_cxcywh(bbox) -> torch.Tensor:
    x0, y0, x1, y1 = bbox.unbind(-1)
    new_bbox = [(x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0), (y1 - y0)]
    return torch.stack(new_bbox, dim=-1)


class MSRCM(nn.Module):
    def __init__(self,cls_input_dim, bg_input_dim, hidden_dim, num_cls_layers, roi_align, cls_temp):
        super().__init__()
        self.cls_temp = cls_temp
        self.roi_align = roi_align
        self.per_cls_cnn = SuppportRegionNet(cls_input_dim, hidden_dim, num_layers=num_cls_layers)
        self.bg_cnn = SuppportRegionNet(bg_input_dim, hidden_dim, num_layers=num_cls_layers)

        self.c_erf = nn.Sequential(
                nn.Conv2d(1024, erf_dim, kernel_size=1, stride=1, padding=0),nn.BatchNorm2d(erf_dim),nn.ReLU(),
                nn.Conv2d(erf_dim, erf_dim, kernel_size=3, stride=1, padding=1),nn.BatchNorm2d(erf_dim),nn.ReLU(),
                nn.Conv2d(erf_dim, erf_dim, kernel_size=3, stride=1, padding=1),nn.BatchNorm2d(erf_dim),nn.ReLU(),
                nn.Conv2d(erf_dim, erf_dim, kernel_size=3, stride=1, padding=1),nn.BatchNorm2d(erf_dim),nn.ReLU(),
        )

        self.pj_erf_cls = nn.Conv2d(erf_dim, erf_dim, kernel_size=1, stride=1, padding=0)
        
        self.c_extract_cls = nn.Sequential(
            nn.Conv2d(384 + erf_dim, 384, kernel_size=1, stride=1, padding=0),nn.BatchNorm2d(384),nn.ReLU(),
            nn.Conv2d(384, 384, kernel_size=3, stride=1, padding=1),nn.BatchNorm2d(384),nn.ReLU(),
            nn.Conv2d(384, 384, kernel_size=3, stride=1, padding=1),nn.BatchNorm2d(384),nn.ReLU(),
            nn.Conv2d(384, 384, kernel_size=1, stride=1, padding=0),
        )
            
        self.num_timesteps = 1000
    
            
        self.time_mlp = nn.Sequential(
                SinusoidalPositionEmbeddings(512),
                nn.Linear(512,2048),
                nn.GELU(),
                nn.Linear(2048, 2048),
        )
    
    def forward_erf_rois(self, rois, expand_rate, num_active_classes, patch_tokens):
        large_rois = rois.clone()
        
        #》》》》》》》》》》》》》》》》》》》》》》》》》》》》》》》》》》》
        xywh = box_xyxy_to_cxcywh(large_rois[:,1:])
        xywh[:, 2:] =  xywh[:, 2:]  * expand_rate
        large_rois[:,1:] = box_cxcywh_to_xyxy(xywh)
        
        #large_rois[:,1:]  =  large_rois[:,1:] * expand_rate
        #<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<

        
        large_roi_features = self.roi_align(patch_tokens, large_rois)
        erf_roi_features = self.c_erf(large_roi_features)        
        N, _, S, _ = erf_roi_features.shape

        erf_roi_features_cls = self.pj_erf_cls(erf_roi_features)
        #erf_roi_features_bg = self.pj_erf_bg(erf_roi_features)

        
        Dcls = erf_roi_features_cls.shape[1]
        #Dbg = erf_roi_features_bg.shape[1]
        
        
        erf_roi_features_cls = erf_roi_features_cls.unsqueeze(1).expand(-1,num_active_classes,-1,-1,-1).reshape(N * num_active_classes, Dcls, S, S)
        
        #erf_roi_features_bg = erf_roi_features_bg.unsqueeze(1).expand(-1,1,-1,-1,-1).reshape(N * 1, Dbg, S, S)
        return erf_roi_features_cls#, erf_roi_features_bg
    
    def pre_forward(self, bs, timestep, rois, num_active_classes, patch_tokens, per_cls_input, bg_per_cls_input):
        t_emb = self.time_mlp(timestep)
    
        expand_rate = MER + (ER-MER) * (timestep /  self.num_timesteps)
        expand_rate = expand_rate[:,None].expand(-1,2)
        erf_roi_features_cls = self.forward_erf_rois(rois, expand_rate, num_active_classes, patch_tokens)
        
        #per_cls_input            
        feature_inputs = torch.cat([erf_roi_features_cls, per_cls_input], 1)
        out = self.c_extract_cls(feature_inputs)
        per_cls_input = per_cls_input + out
        
        xt = torch.randn([per_cls_input.shape[0], xt_layer_dim], device = per_cls_input.device)
        xt_bg = torch.randn([ bg_per_cls_input.shape[0], xt_layer_dim], device = bg_per_cls_input.device)
       
        # (Nxclasses) x 1
        cls_logits, latent = self.per_cls_cnn(per_cls_input, xt, t_emb, num_active_classes)
        bg_logits, bg_latent = self.bg_cnn(bg_per_cls_input, xt_bg, t_emb)
        

        if isinstance(cls_logits, list):
            cls_logits = [v.reshape(bs, num_active_classes) for v in cls_logits]
        else:
            cls_logits = cls_logits.reshape(bs, num_active_classes)
                
        if isinstance(bg_logits, list):
            logits = []
            for c,b in zip(cls_logits, bg_logits):
                logits.append(torch.cat([c, b], dim=1) / self.cls_temp)
        else:
            # N x (classes + 1)
            logits = torch.cat([cls_logits, bg_logits], dim=1)
            logits = logits / self.cls_temp
        return logits, latent, 

    def reg_forward(self, pred_rois, gt_rois=None, img_h=-1, img_w=-1, pooler_size=14, timesteps = None):
        device = pred_rois.device
        N = len(pred_rois)
        assert img_h > 0 and img_w > 0
        if gt_rois is not None:
            assert len(pred_rois) == len(gt_rois)
        expand_rate = 8 - 7 * (timesteps /  self.num_timesteps)
        expand_rate =  torch.sqrt(expand_rate)

        
        tmp = box_xyxy_to_cxcywh(pred_rois)
        tmp[:, 2] *= expand_rate
        tmp[:, 3] *= expand_rate

        expanded_rois = box_cxcywh_to_xyxy(tmp)
        expanded_rois = box_xyxy_clamp(expanded_rois, h=img_h, w=img_w)

        # gt guarantee expansion
        if gt_rois is not None:
            gt_expanded_rois = box_merge(pred_rois, gt_rois) # N x 4
            final_rois = box_merge(expanded_rois, gt_expanded_rois)
            covered_flag = torch.all(final_rois == expanded_rois, dim=1)
        else:
            final_rois = expanded_rois
            covered_flag = None
        
        x, y = torch.arange(pooler_size, device=device), torch.arange(pooler_size, device=device)
        x, y = x[None, ...].repeat(N, 1), y[None, ...].repeat(N, 1) # N x K
        start_point = final_rois[:, :2] # left top
        wh = box_xyxy_to_cxcywh(final_rois)[:, 2:]
        grid_step = wh / pooler_size
        init_grid_step = grid_step / 2
        
        x = x * grid_step[:, :1] + init_grid_step[:, :1] + start_point[:, :1] # N x K
        y = y * grid_step[:, 1:] + init_grid_step[:, 1:] + start_point[:, 1:] # N x K
    
        mask_w = (x >= pred_rois[:, 0].unsqueeze(1)) & (x <= pred_rois[:, 2].unsqueeze(1)) 
        mask_h = (y >= pred_rois[:, 1].unsqueeze(1)) & (y <= pred_rois[:, 3].unsqueeze(1))
        pred_roi_mask = mask_h.reshape(N, -1, 1) * mask_w.reshape(N, 1, -1)
    
        if gt_rois is not None:
            mask_w = (x >= gt_rois[:, 0].unsqueeze(1)) & (x <= gt_rois[:, 2].unsqueeze(1)) 
            mask_h = (y >= gt_rois[:, 1].unsqueeze(1)) & (y <= gt_rois[:, 3].unsqueeze(1))
            gt_roi_mask = mask_h.reshape(N, -1, 1) * mask_w.reshape(N, 1, -1)
        else:
            gt_roi_mask = None
        return final_rois, pred_roi_mask, gt_roi_mask, covered_flag
    def forward(self, bs, rois,num_classes, num_active_classes, patch_tokens, per_cls_input, bg_per_cls_input, class_indices):
        #print('class', num_classes, num_active_classes)
        if self.training:
            timestep = torch.randint(0, self.num_timesteps, (rois.shape[0],), device=per_cls_input.device).long()
            logits, latent,  = self.pre_forward(bs,timestep, rois, num_active_classes, patch_tokens, \
                                                              per_cls_input, bg_per_cls_input)
        else:
            logits_ct = [None] * 5
            vcs = []
            timestep = (torch.zeros(rois.shape[0], device=per_cls_input.device)*1000).long()
                    
            bg = torch.ones(class_indices.shape[0],1) * num_classes
            class_indices_my = torch.cat([class_indices,bg.to(class_indices.device)],-1)
                    
            for i in range(5):
                timestep_ct = (timestep + self.num_timesteps//5 * i + 1) % self.num_timesteps
                logits_ct[i], latent_ct,  = self.pre_forward(bs,timestep_ct, rois, num_active_classes, patch_tokens, \
                                                                      per_cls_input, bg_per_cls_input)
                softmax_logits_ct = F.softmax(logits_ct[i], -1)
                v, ix = softmax_logits_ct.max(-1)
                c = torch.gather(class_indices_my, 1, ix.unsqueeze(1)).squeeze(1)
                vcs.append(torch.cat([v[None,:], c[None,:],timestep_ct[None, :]],0)[None, ...])
                logits_ct[i] = logits_ct[i][None,:]

            dets = torch.cat(vcs,0).permute(-1,0,1)
            logits_ct = torch.cat(logits_ct, 0 )
            exp_idx = torch.where(dets[...,1].std(-1)==0)[0]
            nexp_idx = torch.where(dets[...,1].std(-1)!=0)[0]
            nequ_dets = dets[nexp_idx]
            dets_idx = torch.zeros(dets.shape[0], device = per_cls_input.device).long()

            freq_obj_idx, _ = torch.mode(nequ_dets[...,1], dim=1)
            has_80 = (nequ_dets[...,1] == num_classes).any(dim=1)  # [256], bool
            freq_obj_idx[has_80] = num_classes
                        
            tmp_scores = torch.zeros_like(nequ_dets[...,1], device = per_cls_input.device)#.long()
            cidx = nequ_dets[...,1] == freq_obj_idx.unsqueeze(-1).expand(-1,5)
            tmp_scores[cidx] = nequ_dets[...,0][cidx]
                        
            argmax_tmp_idx = tmp_scores.argmax(-1)
            dets_idx[nexp_idx] = argmax_tmp_idx
                        
            #处理时间步长结果相同的样本
            dets_idx[exp_idx] = dets[exp_idx][...,0].argmax(-1)
            #索引
            #print(dets_idx.shape,all_logits.shape)
            logits = torch.gather(logits_ct, 0, dets_idx.view(1,-1,1).expand(-1,-1,11)).squeeze(0)
            reg_timesteps = dets_idx * 249
        return logits
