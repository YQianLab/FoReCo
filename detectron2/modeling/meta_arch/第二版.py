# Copyright (c) Facebook, Inc. and its affiliates.
import math
import random
import logging
import numpy as np
from typing import Dict, List, Optional, Tuple
from numpy.lib import pad
import torch
from torch import nn
from torch.nn import functional as F
from random import randint
from torch.cuda.amp import autocast


from detectron2.config import configurable, get_cfg
from detectron2.data.detection_utils import convert_image_to_rgb
from detectron2.structures import ImageList, Instances, Boxes
from detectron2.utils.events import get_event_storage
from detectron2.utils.logger import log_first_n

from ..backbone import Backbone, build_backbone
from ..postprocessing import detector_postprocess
from ..proposal_generator import build_proposal_generator
import warnings
from detectron2.data.datasets.coco_zeroshot_categories import COCO_SEEN_CLS, \
    COCO_UNSEEN_CLS, COCO_OVD_ALL_CLS
from ..roi_heads import build_roi_heads
from ..matcher import Matcher
from .build import META_ARCH_REGISTRY


from PIL import Image
import copy
from ..backbone.fpn import build_resnet_fpn_backbone
from detectron2.utils.comm import gather_tensors, MILCrossEntropy

from detectron2.layers.roi_align import ROIAlign
from torchvision.ops.boxes import box_area, box_iou

from torchvision.ops import sigmoid_focal_loss

from detectron2.modeling.roi_heads.fast_rcnn import fast_rcnn_inference
from detectron2.modeling.box_regression import Box2BoxTransform
from detectron2.structures import Boxes, Instances
from fvcore.nn import giou_loss, smooth_l1_loss
from detectron2.structures.masks import PolygonMasks

from lib.dinov2.layers.block import Block
from lib.regionprop import augment_rois, region_coord_2_abs_coord, abs_coord_2_region_coord, SpatialIntegral, box_xyxy_clamp, box_merge
from lib.categories import SEEN_CLS_DICT, ALL_CLS_DICT

#=================================================================================================================================

USE_DIFF = True
if USE_DIFF:
    import warnings

    # 忽略所有警告
    warnings.filterwarnings("ignore")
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

    class SymmetricComparator(nn.Module):
        def __init__(self, input_dim=512, hidden_dims=[512, 256, 128], dropout=0.4, use_bn=True):
            super().__init__()
            self.use_bn = use_bn
            self.layers = nn.ModuleList()
            self.norms = nn.ModuleList()
    
            dims = [2 * input_dim] + hidden_dims
            for i in range(len(hidden_dims)):
                self.layers.append(nn.Linear(dims[i], dims[i+1]))
                if self.use_bn:
                    self.norms.append(nn.LayerNorm(dims[i+1]))
                else:
                    self.norms.append(nn.Identity())
            self.out = nn.Linear(hidden_dims[-1], 1)
            self.dropout = nn.Dropout(dropout)
    
        def forward(self, featA, featB):
            # 对称化输入
            sum_feat = featA + featB
            diff_feat = featA - featB
            x = torch.cat([sum_feat, diff_feat], dim=-1)  # [batch, 1024]
    
            # 多层 MLP + Norm + Dropout
            for layer, norm in zip(self.layers, self.norms):
                x = layer(x)
                x = norm(x)
                x = F.relu(x)

            #可删
            x = self.dropout(x)
            score = self.out(x)  # [batch, 1]
            return score
    
    
    class MyPropagateNet(nn.Module):
        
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
            if USE_DIFF:
                self.xt_layer = nn.Sequential(
                        nn.Conv2d(input_dim, 512, kernel_size=3, stride=1, padding=1),
                        nn.BatchNorm2d(512),
                        nn.ReLU(),
                        nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
                        nn.BatchNorm2d(512),
                        nn.ReLU(),
                        nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
                        nn.BatchNorm2d(512),
                        nn.ReLU(),
                        nn.Conv2d(512, 512, kernel_size=1, stride=1, padding=0),
                    )
        
                self.pj_xt =  nn.Sequential(
                        nn.Linear(1024, 4096),
                        nn.LayerNorm(4096),
                        nn.ReLU(),
                        nn.Linear(4096, 4096),
                        nn.LayerNorm(4096),
                        nn.ReLU(),
                        nn.Linear(4096, 4096),
                        nn.LayerNorm(4096),
                        nn.ReLU(),
                        nn.Linear(4096, 512),
                )
        
                self.pj_latent = nn.Sequential(
                        nn.Linear(768, 4096),
                        nn.LayerNorm(4096),
                        nn.ReLU(),
                        nn.Linear(4096, 4096),
                        nn.LayerNorm(4096),
                        nn.Linear(4096, 512),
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
                if USE_DIFF:
                    scale_shift  = self.block_time_mlp[i](t_emb)
                    _,emb_size = scale_shift.shape
                    scale_shift = scale_shift[:, None, :].expand(-1,num_actives,-1).reshape(-1, emb_size)
                    scale_shift  = scale_shift[:, :, None, None].expand(-1,-1,embedding.shape[2],embedding.shape[3])
                    scale, shift = scale_shift .chunk(2, dim=1)
                    #print(scale.shape,shift.shape, embedding.shape, scale_shift.shape)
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
    
    
            if USE_DIFF:
                #2222222222222222222222222改22222222222
                #per_cls_cnn
                sub_out = self.xt_layer(x_embedding)
                sub_out = sub_out.sum(dim=[2, 3])
                xt_latent = torch.cat([sub_out,xt],-1)
                xt_latent = xt + self.pj_xt(xt_latent)
                latent = torch.cat([latent, xt_latent],-1)
                latent = self.pj_latent(latent)
                latent_dropout = self.dropout(latent)
                xt_cls = self.class_xt(latent)
                results.append(xt_cls)
                #===================================================
            
            if not self.training:
                results = results[-1]
            return results, latent
#============================================================================================================================

USE_OFFLINE = False
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import nms, box_iou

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
    def __init__(self, channels = 128, dilations = [1,2,4], out_channels = [128,64,32]):
        super().__init__()

        
        
        self.group_convs = nn.ModuleList()
        for i in range(len(dilations)):
            d = dilations[i]
            self.group_convs.append(nn.Sequential(
                nn.Conv2d(channels, out_channels[i], kernel_size=3, stride=1, padding=d, dilation= d),
                nn.BatchNorm2d(out_channels[i]),
                nn.ReLU(),))
        self.norm_conv = nn.Conv2d(128+64+32, 128, kernel_size=1, stride=1)
    def forward(self, x):
        outs = []
        for i in range(len(self.group_convs)):
            outs.append(self.group_convs[i](x))

        ret = torch.cat(outs,1)
        ret = self.norm_conv(ret)
        return ret
        
        
            
        
class AnchorBasedCandidateScoreNet(nn.Module):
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


            #            channels = input_dim if i == 0 else hidden_dim
            #    nn.Sequential(
            #    nn.Conv2d(mid_channels[i], mid_channels[i+1], kernel_size=3, stride=1, padding=1, dilation= dilationns[i]),
            #    nn.BatchNorm2d(mid_channels[i+1]),
            #    nn.ReLU(),))
            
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
            active_class = 15#20
        else:
            active_class = 20#80
        total_score = init_scores.flatten(1,2).mean(1)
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
   
   
#==================================================

def elementwise_box_iou(boxes1, boxes2) -> Tuple[torch.Tensor]:
    area1 = box_area(boxes1)
    area2 = box_area(boxes2)

    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])  # [N,M,2]
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])  # [N,M,2]

    wh = (rb - lt).clamp(min=0)  # [N,M,2]
    inter = wh[:, :, 0] * wh[:, :, 1]  # [N,M]

    union = area1[:, None] + area2 - inter

    iou = inter / (union + 1e-6)
    return iou, union


def generalized_box_iou(boxes1, boxes2) -> torch.Tensor:
    """
    Generalized IoU from https://giou.stanford.edu/

    The input boxes should be in (x0, y0, x1, y1) format

    Args:
        boxes1: (torch.Tensor[N, 4]): first set of boxes
        boxes2: (torch.Tensor[M, 4]): second set of boxes

    Returns:
        torch.Tensor: a NxM pairwise matrix containing the pairwise Generalized IoU
        for every element in boxes1 and boxes2.
    """
    # degenerate boxes gives inf / nan results
    # so do an early check

    assert (boxes1[:, 2:] >= boxes1[:, :2]).all()
    assert (boxes2[:, 2:] >= boxes2[:, :2]).all()
    iou, union = elementwise_box_iou(boxes1, boxes2)

    lt = torch.min(boxes1[:, None, :2], boxes2[:, :2])
    rb = torch.max(boxes1[:, None, 2:], boxes2[:, 2:])

    wh = (rb - lt).clamp(min=0)  # [N,M,2]
    area = wh[:, :, 0] * wh[:, :, 1]

    return iou - (area - union) / (area + 1e-6)


def interpolate(seq, T, mode='linear', force=False):
    # seq: B x C x L
    if (seq.shape[-1] < T) or force:
        return F.interpolate(seq, T, mode=mode) 
    else:
    #     # assume is sorted ascending order
        return seq[:, :, -T:]


class PropagateNet(nn.Module):
    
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
        
        # more proj for regression
        self.class_proj = nn.Linear(hidden_dim, 1)

    def forward(self, embedding, mask=None):
        masks = []
        if self.has_input_mask:
            assert mask is not None 
            masks.append(mask.float())
        
        outputs = []
        for i in range(self.num_layers):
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

        if not self.training:
            results = results[-1]
        return results


def dice_loss(
        inputs: torch.Tensor,
        targets: torch.Tensor,
        num_masks: float,
    ):
    """
    Compute the DICE loss, similar to generalized IOU for masks
    Args:
        inputs: A float tensor of arbitrary shape.
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
    """
    inputs = inputs.sigmoid()
    inputs = inputs.flatten(1)
    numerator = 2 * (inputs * targets).sum(-1)
    denominator = inputs.sum(-1) + targets.sum(-1)
    loss = 1 - (numerator + 1) / (denominator + 1)
    return loss.sum() / num_masks

def sigmoid_ce_loss(
        inputs: torch.Tensor,
        targets: torch.Tensor,
        num_masks: float,
    ):
    """
    Args:
        inputs: A float tensor of arbitrary shape.
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
    Returns:
        Loss tensor
    """
    loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")

    return loss.mean(1).sum() / num_masks



def _log_classification_stats(pred_logits, gt_classes):
    num_instances = gt_classes.numel()
    if num_instances == 0:
        return
    pred_classes = pred_logits.argmax(dim=1)
    bg_class_ind = pred_logits.shape[1] - 1

    fg_inds = (gt_classes >= 0) & (gt_classes < bg_class_ind)
    num_fg = fg_inds.nonzero().numel()
    fg_gt_classes = gt_classes[fg_inds]
    fg_pred_classes = pred_classes[fg_inds]

    num_false_negative = (fg_pred_classes == bg_class_ind).nonzero().numel()
    num_accurate = (pred_classes == gt_classes).nonzero().numel()
    fg_num_accurate = (fg_pred_classes == fg_gt_classes).nonzero().numel()

    try:
        storage = get_event_storage()
        storage.put_scalar(f"cls_acc", num_accurate / num_instances)
        if num_fg > 0:
            storage.put_scalar(f"fg_cls_acc", fg_num_accurate / num_fg)
            storage.put_scalar(f"false_neg_ratio", num_false_negative / num_fg)
    except:
        pass


def focal_loss(inputs, targets, gamma=0.5, reduction="mean", bg_weight=0.2, num_classes=None):
    """Inspired by RetinaNet implementation"""
    if targets.numel() == 0 and reduction == "mean":
        return input.sum() * 0.0  # connect the gradient
    
    # focal scaling
    ce_loss = F.cross_entropy(inputs, targets, reduction="none")
    p = F.softmax(inputs, dim=-1)
    p_t = p[torch.arange(p.size(0)).to(p.device), targets]  # get prob of target class
    p_t = torch.clamp(p_t, 1e-7, 1-1e-7) # prevent NaN
    loss = ce_loss * ((1 - p_t) ** gamma)

    # bg loss weight
    if bg_weight >= 0:
        assert num_classes is not None
        loss_weight = torch.ones(loss.size(0)).to(p.device)
        loss_weight[targets == num_classes] = bg_weight
        loss = loss * loss_weight

    if reduction == "mean":
        loss = loss.mean()

    return loss


def distance_embed(x, temperature = 10000, num_pos_feats = 128, scale=10.0):
    # x: [bs, n_dist]
    x = x[..., None]
    scale = 2 * math.pi * scale
    dim_t = torch.arange(num_pos_feats)
    dim_t = temperature ** (2 * torch.div(dim_t, 2, rounding_mode="floor") / num_pos_feats)
    sin_x = x * scale / dim_t.to(x.device)
    emb = torch.stack((sin_x[:, :, 0::2].sin(), sin_x[:, :, 1::2].cos()), dim=3).flatten(2)
    return emb # [bs, n_dist, n_emb]


################################################################################################################

def box_cxcywh_to_xyxy(bbox) -> torch.Tensor:
    """Convert bbox coordinates from (cx, cy, w, h) to (x1, y1, x2, y2)

    Args:
        bbox (torch.Tensor): Shape (n, 4) for bboxes.

    Returns:
        torch.Tensor: Converted bboxes.
    """
    cx, cy, w, h = bbox.unbind(-1)
    new_bbox = [(cx - 0.5 * w), (cy - 0.5 * h), (cx + 0.5 * w), (cy + 0.5 * h)]
    return torch.stack(new_bbox, dim=-1)


def box_xyxy_to_cxcywh(bbox) -> torch.Tensor:
    """Convert bbox coordinates from (x1, y1, x2, y2) to (cx, cy, w, h)

    Args:
        bbox (torch.Tensor): Shape (n, 4) for bboxes.

    Returns:
        torch.Tensor: Converted bboxes.
    """
    x0, y0, x1, y1 = bbox.unbind(-1)
    new_bbox = [(x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0), (y1 - y0)]
    return torch.stack(new_bbox, dim=-1)

def elementwise_box_iou(boxes1, boxes2) -> Tuple[torch.Tensor]:
    """Modified from ``torchvision.ops.box_iou``

    Return both intersection-over-union (Jaccard index) and union between
    two sets of boxes.

    Args:
        boxes1: (torch.Tensor[N, 4]): first set of boxes
        boxes2: (torch.Tensor[M, 4]): second set of boxes

    Returns:
        Tuple: A tuple of NxM matrix, with shape `(torch.Tensor[N, M], torch.Tensor[N, M])`,
        containing the pairwise IoU and union values
        for every element in boxes1 and boxes2.
    """
    area1 = box_area(boxes1)
    area2 = box_area(boxes2)

    lt = torch.max(boxes1[:, :2], boxes2[:, :2])  # [N,2]
    rb = torch.min(boxes1[:, 2:], boxes2[:, 2:])  # [N,2]

    wh = (rb - lt).clamp(min=0)  # [N,2]
    inter = wh[:, 0] * wh[:,1]  # [N,M]

    union = area1 + area2 - inter
    iou = inter / (union + 1e-6)
    return iou, union


@META_ARCH_REGISTRY.register()
class OpenSetDetectorWithExamples(nn.Module):

    @property
    def device(self):
        return self.pixel_mean.device

    def offline_preprocess_image(self, batched_inputs: List[Dict[str, torch.Tensor]]):
        """
        Normalize, pad and batch the input images. Use detectron2 default processing (pixel mean & std).
        Note: Due to FPN size_divisibility, images are padded by right/bottom border. So FPN is consistent with C4 and GT boxes.
        """
        images = [x["image"].to(self.device) for x in batched_inputs]
        if (self.input_format == 'RGB' and self.offline_input_format == 'BGR') or \
            (self.input_format == 'BGR' and self.offline_input_format == 'RGB'):
            images = [x[[2,1,0],:,:] for x in images]
        if self.offline_div_pixel:
            images = [((x / 255.0) - self.offline_pixel_mean) / self.offline_pixel_std for x in images]
        else:
            images = [(x - self.offline_pixel_mean) / self.offline_pixel_std for x in images]
        images = ImageList.from_tensors(images, 0)
        return images

    def preprocess_image(self, batched_inputs: List[Dict[str, torch.Tensor]]):
        """
        Normalize, pad and batch the input images. Use CLIP default processing (pixel mean & std).
        Note: Due to FPN size_divisibility, images are padded by right/bottom border. So FPN is consistent with C4 and GT boxes.
        """
        images = [x["image"].to(self.device) for x in batched_inputs]
        if self.div_pixel:
            images = [((x / 255.0) - self.pixel_mean) / self.pixel_std for x in images]
        else:
            images = [(x - self.pixel_mean) / self.pixel_std for x in images]
        images = ImageList.from_tensors(images, self.backbone.size_divisibility)
        return images

    @staticmethod
    def _postprocess(instances, batched_inputs: List[Dict[str, torch.Tensor]]):
        """
        Rescale the output instances to the target size.
        """
        # note: private function; subject to changes
        processed_results = []
        for results_per_image, input_per_image in zip(
            instances, batched_inputs):
            height = input_per_image["height"]  # original image size, before resizing
            width = input_per_image["width"]  # original image size, before resizing
            r = detector_postprocess(results_per_image, height, width)
            processed_results.append({"instances": r})
        return processed_results

    @configurable
    def __init__(self,
                offline_backbone: Backbone,
                backbone: Backbone,
                offline_proposal_generator: nn.Module, 

                pixel_mean: Tuple[float],
                pixel_std: Tuple[float],

                offline_pixel_mean: Tuple[float],
                offline_pixel_std: Tuple[float],
                offline_input_format: Optional[str] = None,

                class_prototypes_file="",
                bg_prototypes_file="",
                roialign_size=7,
                box_noise_scale=1.0,
                proposal_matcher = None,

                box2box_transform=None,
                smooth_l1_beta=0.0,
                test_score_thresh=0.001,
                test_nms_thresh=0.5,
                test_topk_per_image=100,
                cls_temp=0.1,
                
                num_sample_class=-1,
                seen_cids = [],
                all_cids = [],
                mask_cids = [],
                T_length=128,
                
                bg_cls_weight=0.2,
                batch_size_per_image=128,
                pos_ratio=0.25,
                mult_rpn_score=False,
                num_cls_layers=3,
                use_one_shot= False,
                one_shot_reference= '',
                only_train_mask=True,
                use_mask=True,
                vit_feat_name=None
                ):
        super().__init__()
        if ',' in class_prototypes_file:
            class_prototypes_file = class_prototypes_file.split(',')
        self.register_buffer("pixel_mean", torch.tensor(pixel_mean).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.tensor(pixel_std).view(-1, 1, 1), False)
        self.backbone = backbone # Modify ResNet
        self.bg_cls_weight = bg_cls_weight

        if np.sum(pixel_mean) < 3.0: # converrt pixel value to range [0.0, 1.0] by dividing 255.0
            # assert input_format == 'RGB'
            self.div_pixel = True
        else:
            self.div_pixel = False

        # RPN related 
        self.input_format = "RGB"

        if USE_OFFLINE:
            self.offline_backbone = offline_backbone
            self.offline_proposal_generator = offline_proposal_generator        
        if offline_input_format and offline_pixel_mean and offline_pixel_std:
            self.offline_input_format = offline_input_format
            self.register_buffer("offline_pixel_mean", torch.tensor(offline_pixel_mean).view(-1, 1, 1), False)
            self.register_buffer("offline_pixel_std", torch.tensor(offline_pixel_std).view(-1, 1, 1), False)
            if np.sum(offline_pixel_mean) < 3.0: # converrt pixel value to range [0.0, 1.0] by dividing 255.0
                assert offline_input_format == 'RGB'
                self.offline_div_pixel = True
            else:
                self.offline_div_pixel = False
        
        
        self.proposal_matcher = proposal_matcher
        
        # class_prototypes_file
        #  prototypes, class_order_for_inference
        if isinstance(class_prototypes_file, str):
            dct = torch.load(class_prototypes_file, weights_only= False)
            prototypes = dct['prototypes']
            if 'label_names' not in dct:
                warnings.warn("label_names not found in class_prototypes_file, using COCO_SEEN_CLS + COCO_UNSEEN_CLS")
                prototype_label_names = COCO_SEEN_CLS + COCO_UNSEEN_CLS
                assert len(prototype_label_names) == len(prototypes)
            else:
                prototype_label_names = dct['label_names']
        elif isinstance(class_prototypes_file, list):
            p1, p2 = torch.load(class_prototypes_file[0], weights_only= False), torch.load(class_prototypes_file[1], weights_only= False)
            if 'origin_label_names' in p1 or 'origin_label_names' in p2:
                assert 'origin_label_names' in p2
                oneshot_num_classes = len(p2['origin_label_names'])
                oneshot_sample_pool = len(p2['label_names']) // oneshot_num_classes
                embed_size = p2['prototypes'].shape[-1]
                oneshot_prototypes = p2['prototypes'].reshape(oneshot_num_classes, oneshot_sample_pool, -1, embed_size)

                self.base_prototypes = p1['prototypes']
                self.oneshot_prototypes = oneshot_prototypes

                oneshot_prototypes = oneshot_prototypes[
                    torch.arange(oneshot_num_classes), 
                    torch.randint(0, oneshot_sample_pool, (oneshot_num_classes,))]

                prototypes = torch.cat([p1['prototypes'], oneshot_prototypes], dim=0)
                prototype_label_names = p1['label_names'] + p2['origin_label_names']
            else:
                prototypes = torch.cat([p1['prototypes'], p2['prototypes']], dim=0)
                prototype_label_names = p1['label_names'] + p2['label_names']
        else:
            raise NotImplementedError()

        if len(prototypes.shape) == 3:
            class_weights = F.normalize(prototypes.mean(dim=1), dim=-1)
        else:
            class_weights = F.normalize(prototypes, dim=-1)
        
        self.num_train_classes = len(seen_cids)
        self.num_classes = len(all_cids)

        for c in all_cids:
            if c not in prototype_label_names:
                prototype_label_names.append(c)
                mask_cids.append(c)
                class_weights = torch.cat([class_weights, torch.zeros(1, class_weights.shape[-1])], dim=0)
        
        train_class_order = [prototype_label_names.index(c) for c in seen_cids]
        test_class_order = [prototype_label_names.index(c) for c in all_cids]

        self.label_names = prototype_label_names

        assert -1 not in train_class_order and -1 not in test_class_order

        self.register_buffer("train_class_weight", class_weights[torch.as_tensor(train_class_order)])
        self.register_buffer("test_class_weight", class_weights[torch.as_tensor(test_class_order)])
        self.test_class_order = test_class_order

        self.all_labels = all_cids
        self.seen_labels = seen_cids

        self.train_class_mask = None
        self.test_class_mask = None

        if len(mask_cids) > 0:
            self.train_class_mask = torch.as_tensor([c in mask_cids for c in seen_cids])
            if self.train_class_mask.sum().item() == 0:
                self.train_class_mask = None

            self.test_class_mask = torch.as_tensor([c in mask_cids for c in all_cids])

        bg_protos = torch.load(bg_prototypes_file, weights_only= False)
        if isinstance(bg_protos, dict):  # NOTE: connect to dict output of `generate_prototypes`
            bg_protos = bg_protos['prototypes']
        if len(bg_protos.shape) == 3:
            bg_protos = bg_protos.flatten(0, 1)
        self.register_buffer("bg_tokens", bg_protos)
        self.num_bg_tokens = len(self.bg_tokens)


        self.roialign_size = roialign_size
        self.roi_align = ROIAlign(roialign_size, 1 / backbone.patch_size, sampling_ratio=-1)
        # input: NCHW, Bx5, output BCKK
        self.box_noise_scale = box_noise_scale


        self.T = T_length
        self.Tpos_emb = 128
        self.Temb = 128
        self.Tbg_emb = 128
        hidden_dim = 256
        # N x C x 14 x 14 -> N x 1 
        self.ce = nn.CrossEntropyLoss()
        self.fc_intra_class = nn.Linear(self.Tpos_emb, self.Temb)
        self.fc_other_class = nn.Linear(self.T, self.Temb)
        self.fc_back_class = nn.Linear(self.num_bg_tokens, self.Tbg_emb)

        cls_input_dim = self.Temb * 2 + self.Tbg_emb
        bg_input_dim = self.Temb + self.Tbg_emb
        
        if USE_DIFF:
            self.per_cls_cnn = MyPropagateNet(cls_input_dim, hidden_dim, num_layers=num_cls_layers)
            self.bg_cnn = MyPropagateNet(bg_input_dim, hidden_dim, num_layers=num_cls_layers)
        else:       
            self.per_cls_cnn = PropagateNet(cls_input_dim, hidden_dim, num_layers=num_cls_layers)
            self.bg_cnn = PropagateNet(bg_input_dim, hidden_dim, num_layers=num_cls_layers)

        self.fc_bg_class = nn.Linear(self.T, self.Temb)

        self.box2box_transform = box2box_transform
        self.smooth_l1_beta = smooth_l1_beta
        self.test_score_thresh = test_score_thresh
        self.test_nms_thresh = test_nms_thresh
        self.test_topk_per_image = test_topk_per_image

        self.reg_roialign_size = 20
        self.reg_roi_align = ROIAlign(self.reg_roialign_size, 1 / backbone.patch_size, sampling_ratio=-1)

        reg_feat_dim = self.Temb * 2

        self.rp1 = nn.Sequential(
            nn.Conv2d(reg_feat_dim + 1, hidden_dim, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(),
        )
        self.rp1_out = nn.Conv2d(hidden_dim, 1, kernel_size=3, stride=1, padding=1)

        self.rp2 = nn.Sequential(
            nn.Conv2d(reg_feat_dim + 2, hidden_dim, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(),
        )
        self.rp2_out = nn.Conv2d(hidden_dim, 1, kernel_size=3, stride=1, padding=1)

        self.rp3 = nn.Sequential(
            nn.Conv2d(reg_feat_dim + 3, hidden_dim, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(),
        )
        self.rp3_out = nn.Conv2d(hidden_dim, 1, kernel_size=3, stride=1, padding=1)

        self.rp4 = nn.Sequential(
            nn.Conv2d(reg_feat_dim + 4, hidden_dim, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(),
        )
        self.rp4_out = nn.Conv2d(hidden_dim, 1, kernel_size=3, stride=1, padding=1)
        
        self.rp5 = nn.Sequential(
            nn.Conv2d(reg_feat_dim + 5, hidden_dim, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(),
        )
        self.rp5_out = nn.Conv2d(hidden_dim, 1, kernel_size=3, stride=1, padding=1)

        self.r2c = SpatialIntegral(self.reg_roialign_size)

        self.reg_intra_dist_emb = nn.Linear(self.Tpos_emb, self.Temb)
        self.reg_bg_dist_emb = nn.Linear(self.num_bg_tokens, self.Temb)

        self.cls_temp = cls_temp
        self.evaluation_shortcut = False
        self.num_sample_class = num_sample_class
        self.batch_size_per_image = batch_size_per_image
        self.pos_ratio = pos_ratio
        self.mult_rpn_score = mult_rpn_score

        self.use_one_shot = use_one_shot

        self.one_shot_ref = None

        if use_one_shot:
            self.one_shot_ref = torch.load(one_shot_reference , weights_only= False)

        
        
        # ---------- mask related layers --------- # 
        self.only_train_mask = only_train_mask if use_mask else False
        self.use_mask = use_mask

        self.vit_feat_name = vit_feat_name

        if self.use_mask:

            self.mask_roialign_size = 14
            self.mask_roi_align = ROIAlign(self.mask_roialign_size, 1 / backbone.patch_size, sampling_ratio=-1)

            self.mask_intra_dist_emb = nn.Linear(self.Tpos_emb, self.Temb)
            self.mask_bg_dist_emb = nn.Linear(self.num_bg_tokens, self.Temb)

            num_mask_regression_layers = 5
            self.use_init_mask = True

            layer_start_offset = 1 if self.use_init_mask else 0
            self.use_mask_feat_input = True
            self.use_mask_dropout = True
            self.use_mask_inst_norm = True
            self.use_focal_mask = True
            self.use_mask_ms_feat = True

            feat_inp_dim = 256 if self.use_mask_feat_input else 0

            if self.use_mask_feat_input:
                if self.use_mask_ms_feat:
                    self.mask_feat_compress = nn.ModuleList([nn.Conv2d(self.train_class_weight.shape[-1], feat_inp_dim, 1, 1, 0)
                                                            for _ in range(3)])
                    feat_inp_dim = feat_inp_dim * 3
                else:
                    self.mask_feat_compress = nn.Conv2d(self.train_class_weight.shape[-1], feat_inp_dim, 1, 1, 0)
            
            if self.use_init_mask:
                self.fc_init_mask = nn.Conv2d(1, 1, 1, 1, 0)   
                self.fc_init_mask.weight.data.fill_(1.0)
                self.fc_init_mask.bias.data.fill_(0.0)
            
            if self.use_mask_dropout:
                self.mask_dropout = nn.Dropout2d(p=0.5)
            
            hidden_dim = 384

            self.mp_layers = nn.ModuleList([
                nn.Sequential(
                nn.Conv2d(((self.Temb * 2 + feat_inp_dim) if i == 0 else hidden_dim) + i + layer_start_offset, hidden_dim, 
                        kernel_size=3, stride=1, padding=1),
                nn.InstanceNorm2d(hidden_dim, affine=True) if self.use_mask_inst_norm else nn.BatchNorm2d(hidden_dim),
                nn.ReLU(),
            ) for i in range(num_mask_regression_layers)])
            self.mp_out_layers = nn.ModuleList([
                nn.Conv2d(hidden_dim, 1, kernel_size=3, stride=1, padding=1)
                for i in range(num_mask_regression_layers)
            ])
            self.mask_deconv = nn.Sequential(
                nn.ConvTranspose2d(hidden_dim + num_mask_regression_layers + layer_start_offset, 
                                hidden_dim, kernel_size=2, stride=2, padding=0),
                nn.InstanceNorm2d(hidden_dim, affine=True) if self.use_mask_inst_norm else nn.BatchNorm2d(hidden_dim),
                nn.ReLU()
            )
            self.mask_predictor = nn.Conv2d(hidden_dim, 1, kernel_size=1, stride=1, padding=0)

            if self.only_train_mask:
                self.turn_off_box_training(force=True)
                self.turn_off_cls_training(force=True)

        if USE_DIFF:
            #改=============================================
            
            self.c_erf = nn.Sequential(
                nn.Conv2d(1024, 512, kernel_size=1, stride=1, padding=0),nn.BatchNorm2d(512),nn.ReLU(),
                nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),nn.BatchNorm2d(512),nn.ReLU(),
                nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),nn.BatchNorm2d(512),nn.ReLU(),
                nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),nn.BatchNorm2d(512),nn.ReLU(),
                )

            self.pj_erf_cls = nn.Conv2d(512, 384, kernel_size=1, stride=1, padding=0)
            #self.pj_erf_bg = nn.Conv2d(512, 256, kernel_size=1, stride=1, padding=0)
    
            self.c_extract_cls = nn.Sequential(
                nn.Conv2d(384 * 2, 384, kernel_size=1, stride=1, padding=0),nn.BatchNorm2d(384),nn.ReLU(),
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
        self.abcnet = AnchorBasedCandidateScoreNet()
            
    
    def turn_off_cls_training(self, force=False):
        self._turn_off_modules([
            self.fc_intra_class,
            self.fc_other_class,
            self.fc_back_class,
            self.per_cls_cnn,
            self.bg_cnn,
            self.fc_bg_class
        ], force)

    def turn_off_box_training(self, force=False):
        self._turn_off_modules([
            self.reg_intra_dist_emb,
            self.reg_bg_dist_emb,
            self.r2c,
            self.rp1,
            self.rp1_out,
            self.rp2,
            self.rp2_out,
            self.rp3,
            self.rp3_out,
            self.rp4,
            self.rp4_out,
            self.rp5,
            self.rp5_out,
        ], force)

    def _turn_off_modules(self, modules, force):
        for m in modules:
            if m.training or force: 
                m.eval()
                for p in m.parameters():
                    p.requires_grad = False

    @classmethod
    def from_config(cls, cfg, use_bn=False):
        
        offline_cfg = get_cfg()
        offline_cfg.merge_from_file(cfg.DE.OFFLINE_RPN_CONFIG)
        if cfg.DE.OFFLINE_RPN_LSJ_PRETRAINED: # large-scale jittering (LSJ) pretrained RPN
            offline_cfg.MODEL.BACKBONE.FREEZE_AT = 0 # make all fronzon layers to "SyncBN"
            offline_cfg.MODEL.RESNETS.NORM = "BN" # 5 resnet layers
            offline_cfg.MODEL.FPN.NORM = "BN" # fpn layers
            # offline_cfg.MODEL.RESNETS.NORM = "SyncBN" # 5 resnet layers
            # offline_cfg.MODEL.FPN.NORM = "SyncBN" # fpn layers
            offline_cfg.MODEL.RPN.CONV_DIMS = [-1, -1] # rpn layers
        if cfg.DE.OFFLINE_RPN_NMS_THRESH:
            offline_cfg.MODEL.RPN.NMS_THRESH = cfg.DE.OFFLINE_RPN_NMS_THRESH  # 0.9
        if cfg.DE.OFFLINE_RPN_POST_NMS_TOPK_TEST:
            offline_cfg.MODEL.RPN.POST_NMS_TOPK_TEST = cfg.DE.OFFLINE_RPN_POST_NMS_TOPK_TEST # 1000
    
            
        if USE_OFFLINE:
            # create offline backbone and RPN
            offline_backbone = build_backbone(offline_cfg)
            offline_rpn = build_proposal_generator(offline_cfg, offline_backbone.output_shape())
    
            # convert to evaluation mode
            for p in offline_backbone.parameters(): p.requires_grad = False
            for p in offline_rpn.parameters(): p.requires_grad = False
            offline_backbone.eval()
            offline_rpn.eval()
        

        backbone = build_backbone(cfg)
        for p in backbone.parameters(): p.requires_grad = False
        backbone.eval()

        if cfg.DE.OUT_INDICES:
            vit_feat_name = f'res{cfg.DE.OUT_INDICES[-1]}'
        else:
            vit_feat_name = f'res{backbone.n_blocks - 1}'

        return {
            "backbone": backbone,
            "pixel_mean": cfg.MODEL.PIXEL_MEAN,
            "pixel_std": cfg.MODEL.PIXEL_STD,
            "class_prototypes_file": cfg.DE.CLASS_PROTOTYPES,
            "bg_prototypes_file": cfg.DE.BG_PROTOTYPES,

            "roialign_size": cfg.MODEL.ROI_BOX_HEAD.POOLER_RESOLUTION,

            "offline_backbone": offline_backbone if USE_OFFLINE else None,
            "offline_proposal_generator": offline_rpn if USE_OFFLINE else None, 
            "offline_input_format": offline_cfg.INPUT.FORMAT if offline_cfg else None,
            "offline_pixel_mean": offline_cfg.MODEL.PIXEL_MEAN if offline_cfg else None,
            "offline_pixel_std": offline_cfg.MODEL.PIXEL_STD if offline_cfg else None,
            
            "proposal_matcher": Matcher(
                cfg.MODEL.ROI_HEADS.IOU_THRESHOLDS,
                cfg.MODEL.ROI_HEADS.IOU_LABELS,
                allow_low_quality_matches=False,
            ),

            # regression
            "box2box_transform": Box2BoxTransform(weights=cfg.MODEL.ROI_BOX_HEAD.BBOX_REG_WEIGHTS),
            "smooth_l1_beta"        : cfg.MODEL.ROI_BOX_HEAD.SMOOTH_L1_BETA,
            "test_score_thresh"     : cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST,
            "test_nms_thresh"       : cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST,
            "test_topk_per_image"   : cfg.TEST.DETECTIONS_PER_IMAGE,

            "box_noise_scale": 0.5,

            "cls_temp": cfg.DE.TEMP,
            
            "num_sample_class": cfg.DE.TOPK,
            
            
            "seen_cids": SEEN_CLS_DICT[cfg.DATASETS.TRAIN[0]],
            "all_cids": ALL_CLS_DICT[cfg.DATASETS.TRAIN[0]],
            "T_length": cfg.DE.T,
            
            "bg_cls_weight": cfg.DE.BG_CLS_LOSS_WEIGHT,
            "batch_size_per_image": cfg.DE.RCNN_BATCH_SIZE,
            "pos_ratio": cfg.DE.POS_RATIO,
            
            "mult_rpn_score": cfg.DE.MULTIPLY_RPN_SCORE,

            "num_cls_layers": cfg.DE.NUM_CLS_LAYERS,
            
            "use_one_shot": cfg.DE.ONE_SHOT_MODE,
            "one_shot_reference": cfg.DE.ONE_SHOT_REFERENCE,
            
            "only_train_mask": cfg.DE.ONLY_TRAIN_MASK,
            "use_mask": cfg.MODEL.MASK_ON,
            
            "vit_feat_name": vit_feat_name
        }
    
    def prepare_noisy_boxes(self, gt_boxes, image_shape):
        noisy_boxes = []

        H, W = image_shape[2:]
        H, W = float(H), float(W)

        for box in gt_boxes:
            box = box.repeat(5, 1) # duplicate more noisy boxes
            box_ccwh = box_xyxy_to_cxcywh(box) 

            diff = torch.zeros_like(box_ccwh)
            diff[:, :2] = box_ccwh[:, 2:] / 2
            diff[:, 2:] = box_ccwh[:, 2:] / 2

            rand_sign = (
                torch.randint_like(box_ccwh, low=0, high=2, dtype=torch.float32) * 2.0 - 1.0
            ) 
            rand_part = torch.rand_like(box_ccwh) * rand_sign
            box_ccwh = box_ccwh + torch.mul(rand_part, diff).to(box_ccwh.device) * self.box_noise_scale

            noisy_box = box_cxcywh_to_xyxy(box_ccwh)

            noisy_box[:, 0].clamp_(min=0.0, max=W)
            noisy_box[:, 2].clamp_(min=0.0, max=W)
            noisy_box[:, 1].clamp_(min=0.0, max=H)
            noisy_box[:, 3].clamp_(min=0.0, max=H)

            noisy_boxes.append(noisy_box)

        return noisy_boxes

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

    def diff_forward(self, bs, timestep, rois, num_active_classes, patch_tokens, per_cls_input, bg_per_cls_input):
        t_emb = self.time_mlp(timestep)
    
        expand_rate = 8 - 7 * (timestep /  self.num_timesteps)
        expand_rate = expand_rate[:,None].expand(-1,2)
        erf_roi_features_cls = self.forward_erf_rois(rois, expand_rate, num_active_classes, patch_tokens)
        
        #per_cls_input            
        feature_inputs = torch.cat([erf_roi_features_cls, per_cls_input], 1)
        out = self.c_extract_cls(feature_inputs)
        per_cls_input = per_cls_input + out
        
        #bg_per_cls_inputs
        #bg_feature_inputs = torch.cat([erf_roi_features_bg, bg_per_cls_input], 1)
        #out = self.c_extract_bg(bg_feature_inputs)
        #bg_per_cls_input = bg_per_cls_input + out
        
        xt = torch.randn([per_cls_input.shape[0], 512], device = per_cls_input.device)
        xt_bg = torch.randn([ bg_per_cls_input.shape[0], 512], device = bg_per_cls_input.device)
        #xt = torch.zeros([per_cls_input.shape[0], 512], device = per_cls_input.device)
        #xt_bg = torch.zeros([ bg_per_cls_input.shape[0], 512], device = bg_per_cls_input.device)
        
        # (Nxclasses) x 1
        cls_logits, latent = self.per_cls_cnn(per_cls_input, xt, t_emb, num_active_classes)
        bg_logits, bg_latent = self.bg_cnn(bg_per_cls_input, xt_bg, t_emb)
        
        if True:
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

    def diff_reg_forward(self, pred_rois, gt_rois=None, img_h=-1, img_w=-1, pooler_size=14, timesteps = None):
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
        
    
    def forward(self, batched_inputs: List[Dict[str, torch.Tensor]]):
        bs = len(batched_inputs)
        loss_dict = {}
        if not self.training: assert bs == 1

        if self.training:
            class_weights = self.train_class_weight
        else:
            if self.use_one_shot:
                # assemble weights on the fly
                class_weights = []
                for c in self.all_labels:
                    if c in self.seen_labels:
                        class_weights.append(self.train_class_weight[self.seen_labels.index(c)].cpu())
                    else:
                        token = random.choice(self.one_shot_ref[c])[1]
                        class_weights.append(token)

                class_weights = F.normalize(torch.stack(class_weights), dim=-1)
                class_weights = class_weights.to(self.device)
            else:
                class_weights = self.test_class_weight

        num_classes = len(class_weights)

        with torch.no_grad():
            # with autocast(enabled=True):
            
            offline_images = self.offline_preprocess_image(batched_inputs)
            if USE_OFFLINE:
                if self.offline_backbone.training or self.offline_proposal_generator.training:  
                    self.offline_backbone.eval() 
                    self.offline_proposal_generator.eval()  
                features = self.offline_backbone(offline_images.tensor)
                proposals, _ = self.offline_proposal_generator(offline_images, features, None)     
                
            images = self.preprocess_image(batched_inputs)
        
        with torch.no_grad():
            if self.backbone.training: self.backbone.eval()
            with autocast(enabled=True):
                all_patch_tokens = self.backbone(images.tensor)
                patch_tokens = all_patch_tokens[self.vit_feat_name]
                all_patch_tokens.pop(self.vit_feat_name)
                # patch_tokens = self.backbone(images.tensor)['res11'] 

        with torch.no_grad():
            train_scores = patch_tokens.permute(0,2,3,1) @ class_weights.T
            bg_scores = patch_tokens.permute(0,2,3,1) @ self.bg_tokens.T
            
        if self.training:
            #print(self.num_sample_class, num_classes)
            obj_loss, reg_loss, candidates = self.abcnet(train_scores, bg_scores, images.tensor.shape[-2:], batched_inputs)
            #rois = candidates
            loss_dict["obj_candidate_net_loss"] = obj_loss
            loss_dict["reg_candidate_net_loss"] = reg_loss
            myproposals = [candidates[candidates[:,0]==i][:, 1:] for i in range(bs)] # myproposals是否需要detach作为梯度

        else:
            rois = self.abcnet(train_scores, bg_scores, images.tensor.shape[-2:], batched_inputs)
            

        if self.training or self.use_one_shot: 
            with torch.no_grad():
                gt_instances = [x["instances"].to(self.device) for x in batched_inputs]
                gt_boxes = [x.gt_boxes.tensor for x in gt_instances]
                if USE_OFFLINE:           
                    rpn_boxes = [x.proposal_boxes.tensor for x in proposals]
                else:
                    rpn_boxes = myproposals
                #print("ss", myproposals,"bb", rpn_boxes)
                # could try to use only gt_boxes to see the accuracy
                if self.training:
                    noisy_boxes = self.prepare_noisy_boxes(gt_boxes, images.tensor.shape)
                    boxes = [torch.cat([gt_boxes[i], noisy_boxes[i], rpn_boxes[i]]) 
                            for i in range(len(batched_inputs))]
                else:
                    boxes = rpn_boxes

                class_labels = []
                matched_gt_boxes = []
                resampled_proposals = []

                num_bg_samples, num_fg_samples = [], []
                gt_masks = []

                for proposals_per_image, targets_per_image in zip(boxes, gt_instances):
                    match_quality_matrix = box_iou(
                        targets_per_image.gt_boxes.tensor, proposals_per_image
                    ) # (N, M)
                    matched_idxs, matched_labels = self.proposal_matcher(match_quality_matrix)
                    if len(targets_per_image.gt_classes) > 0:
                        class_labels_i = targets_per_image.gt_classes[matched_idxs]
                    else:
                        # no annotation on this image
                        assert torch.all(matched_labels == 0)
                        class_labels_i = torch.zeros_like(matched_idxs)
                    class_labels_i[matched_labels == 0] = num_classes
                    class_labels_i[matched_labels == -1] = -1
                    
                    if self.training or self.evaluation_shortcut:
                        positive = ((class_labels_i != -1) & (class_labels_i != num_classes)).nonzero().flatten()
                        negative = (class_labels_i == num_classes).nonzero().flatten()

                        batch_size_per_image = self.batch_size_per_image # 512
                        num_pos = int(batch_size_per_image * self.pos_ratio)
                        # protect against not enough positive examples
                        num_pos = min(positive.numel(), num_pos)
                        num_neg = batch_size_per_image - num_pos
                        # protect against not enough negative examples
                        num_neg = min(negative.numel(), num_neg)

                        perm1 = torch.randperm(positive.numel(), device=self.device)[:num_pos]
                        perm2 = torch.randperm(negative.numel())[:num_neg].to(self.device) # torch.randperm(negative.numel(), device=negative.device)[:num_neg]
                        pos_idx = positive[perm1]
                        neg_idx = negative[perm2]
                        sampled_idxs = torch.cat([pos_idx, neg_idx], dim=0)
                    else:
                        sampled_idxs = torch.arange(len(proposals_per_image), device=self.device).long()

                    proposals_per_image = proposals_per_image[sampled_idxs]
                    class_labels_i = class_labels_i[sampled_idxs]
                    
                    if len(targets_per_image.gt_boxes.tensor) > 0:
                        gt_boxes_i = targets_per_image.gt_boxes.tensor[matched_idxs[sampled_idxs]]
                        if self.use_mask:
                            gt_masks_i = targets_per_image.gt_masks[matched_idxs[sampled_idxs]]
                    else:
                        gt_boxes_i = torch.zeros(len(sampled_idxs), 4, device=self.device) # not used anyway
                        if self.use_mask:
                            gt_masks_i = PolygonMasks([[np.zeros(6)],] * len(sampled_idxs)).to(self.device)

                    resampled_proposals.append(proposals_per_image)
                    class_labels.append(class_labels_i)
                    matched_gt_boxes.append(gt_boxes_i)
                    if self.use_mask:
                        gt_masks.append(gt_masks_i)

                    num_bg_samples.append((class_labels_i == num_classes).sum().item())
                    num_fg_samples.append(class_labels_i.numel() - num_bg_samples[-1])
                
                if self.training:
                    storage = get_event_storage()
                    storage.put_scalar("fg_count", np.mean(num_fg_samples))
                    storage.put_scalar("bg_count", np.mean(num_bg_samples))

                class_labels = torch.cat(class_labels)
                matched_gt_boxes = torch.cat(matched_gt_boxes) # for regression purpose.
                if self.use_mask:
                    gt_masks = PolygonMasks.cat(gt_masks)
                
                rois = []
                for bid, box in enumerate(resampled_proposals):
                    batch_index = torch.full((len(box), 1), fill_value=float(bid)).to(self.device) 
                    rois.append(torch.cat([batch_index, box], dim=1))
                rois = torch.cat(rois)
        else:
            if USE_OFFLINE:
                boxes = proposals[0].proposal_boxes.tensor 
                rois = torch.cat([torch.full((len(boxes), 1), fill_value=0).to(self.device) , 
                                boxes], dim=1)

        
        
        roi_features = self.roi_align(patch_tokens, rois) # N, C, k, k
        roi_bs = len(roi_features)

        # roi_features # N x emb x spatial
        #%% #! Classification
        if (self.training and (not self.only_train_mask)) or (not self.training):
            roi_features = roi_features.flatten(2) 
            bs, spatial_size = roi_features.shape[0], roi_features.shape[-1]
            # (N x spatial x emb) @ (emb x class) = N x spatial x class
            feats = roi_features.transpose(-2, -1) @ class_weights.T

            # sample topk classes
            class_topk = self.num_sample_class
            class_indices = None
            if class_topk < 0:
                class_topk = num_classes
                sample_class_enabled = False           
            else:
                if class_topk == 0:
                    class_topk = num_classes
                sample_class_enabled = True

            if sample_class_enabled:
                num_active_classes = class_topk
                init_scores = F.normalize(roi_features.flatten(2).mean(2), dim=1) @ class_weights.T
                topk_class_indices = torch.topk(init_scores, class_topk, dim=1).indices

                if self.training:
                    class_indices = []
                    for i in range(roi_bs):
                        curr_label = class_labels[i].item()
                        topk_class_indices_i = topk_class_indices[i].cpu()
                        if curr_label in topk_class_indices_i or curr_label == num_classes:
                            curr_indices = topk_class_indices_i
                        else:
                            curr_indices = torch.cat([torch.as_tensor([curr_label]), 
                                                topk_class_indices_i[:-1]])
                        class_indices.append(curr_indices)
                    class_indices = torch.stack(class_indices).to(self.device) 
                else:
                    class_indices = topk_class_indices
                
                class_indices = torch.sort(class_indices, dim=1).values
            else:
                num_active_classes = num_classes

            other_classes = [] 
            if sample_class_enabled:
                indexes = torch.arange(0, num_classes, device=self.device)[None, None, :].repeat(bs, spatial_size, 1)
                for i in range(class_topk):
                    cmask = indexes != class_indices[:, i].view(-1, 1, 1)
                    _ = torch.gather(feats, 2, indexes[cmask].view(bs, spatial_size, num_classes - 1)) # N x spatial x classes-1
                    other_classes.append(_[:, :, None, :]) 
            else:
                for c in range(num_classes): # TODO: change to classes sampling during training for LVIS type datasets
                    cmask = torch.ones(num_classes, device=self.device, dtype=torch.bool)
                    cmask[c] = False
                    _ = feats[:, :, cmask] # # N x spatial x classes-1
                    other_classes.append(_[:, :, None, :]) 
            
            other_classes = torch.cat(other_classes, dim=2)  # N x spatial x classes x classes-1
            other_classes = other_classes.permute(0, 2, 1, 3) # N x classes x spatial x classes-1
            other_classes = other_classes.flatten(0, 1) # (Nxclasses) x spatial x classes-1
            other_classes, _ = torch.sort(other_classes, dim=-1)
            other_classes = interpolate(other_classes, self.T, mode='linear') # (Nxclasses) x spatial x T
            other_classes = self.fc_other_class(other_classes) # (Nxclasses) x spatial x emb
            other_classes = other_classes.permute(0, 2, 1) # (Nxclasses) x emb x spatial
            # (Nxclasses) x emb x S x S
            inter_dist_emb = other_classes.reshape(bs * num_active_classes, -1, self.roialign_size, self.roialign_size)

            intra_feats = torch.gather(feats, 2, class_indices[:, None, :].repeat(1, spatial_size, 1)) if sample_class_enabled else feats
            intra_dist_emb = distance_embed(intra_feats.flatten(0, 1), num_pos_feats=self.Tpos_emb) # (Nxspatial) x class x emb TODO: 可以再加一个 linear 层这里
            intra_dist_emb = self.fc_intra_class(intra_dist_emb)
            intra_dist_emb = intra_dist_emb.reshape(bs, spatial_size, num_active_classes, -1)

            # (Nxclasses) x emb x S x S
            intra_dist_emb = intra_dist_emb.permute(0, 2, 3, 1).flatten(0, 1).reshape(bs * num_active_classes, -1, 
                                                                                    self.roialign_size, self.roialign_size)

            bg_feats = roi_features.transpose(-2, -1) @ self.bg_tokens.T # N x spatial x back
            bg_dist_emb = self.fc_back_class(bg_feats) # N x spatial x emb
            bg_dist_emb = bg_dist_emb.permute(0, 2, 1).reshape(bs, -1, self.roialign_size, self.roialign_size)
            # N x emb x S x S

            bg_dist_emb_c = bg_dist_emb[:, None, :, :, :].expand(-1, num_active_classes, -1, -1, -1).flatten(0, 1)
            # (Nxclasses) x emb x S x S

            # (Nxclasses) x EMB x S x S
            per_cls_input = torch.cat([intra_dist_emb, inter_dist_emb, bg_dist_emb_c], dim=1)

            # N x 1
            # feats: N x spatial x class
            cls_dist_feats = interpolate(torch.sort(feats, dim=2).values, self.T, mode='linear') # N x spatial x T
            bg_cls_dist_emb = self.fc_bg_class(cls_dist_feats) # N x spatial x emb
            bg_cls_dist_emb = bg_cls_dist_emb.permute(0, 2, 1).reshape(bs, -1, self.roialign_size, self.roialign_size)
            bg_per_cls_input = torch.cat([bg_cls_dist_emb, bg_dist_emb], dim=1)
            
            
            if USE_DIFF:
                if self.training:
                    timestep = torch.randint(0, self.num_timesteps, (rois.shape[0],), device=self.device).long()
                    logits, latent,  = self.diff_forward(bs,timestep, rois, num_active_classes, patch_tokens, \
                                                              per_cls_input, bg_per_cls_input)
                else:
                    logits_ct = [None] * 5
                    vcs = []
                    timestep = (torch.zeros(rois.shape[0], device=self.device)*1000).long()
                    
                    bg = torch.ones(class_indices.shape[0],1) * num_classes
                    class_indices_my = torch.cat([class_indices,bg.to(class_indices.device)],-1)
                    
                    for i in range(5):
                        timestep_ct = (timestep + self.num_timesteps//5 * i + 1) % self.num_timesteps
                        logits_ct[i], latent_ct,  = self.diff_forward(bs,timestep_ct, rois, num_active_classes, patch_tokens, \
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
                    dets_idx = torch.zeros(dets.shape[0], device = self.device).long()

                    freq_obj_idx, _ = torch.mode(nequ_dets[...,1], dim=1)
                    has_80 = (nequ_dets[...,1] == num_classes).any(dim=1)  # [256], bool
                    freq_obj_idx[has_80] = num_classes
                        
                    tmp_scores = torch.zeros_like(nequ_dets[...,1], device = self.device)#.long()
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
        else:
            if self.training:
                self.turn_off_cls_training()

        #%% #! Regression
        if (self.training and (not self.only_train_mask)) or (not self.training):
            H,W = images.tensor.shape[2:]
            if self.training:
                fg_indices = class_labels != num_classes 
                matched_gt_boxes = matched_gt_boxes[fg_indices] # nx4
                fg_proposals = rois[fg_indices, 1:] # nx4
                fg_batch_inds = rois[fg_indices, :1] # nx5
                fg_class_labels = class_labels[fg_indices]

                reg_bs = len(fg_proposals)
                if USE_DIFF:
                    timesteps = torch.randint(0, self.num_timesteps, (fg_proposals.shape[0],), device=self.device).long()
                    aug_rois, pred_roi_mask, gt_roi_mask, covered_flag = self.diff_reg_forward(fg_proposals, matched_gt_boxes, img_h=H, img_w=W, 
                                                                                          pooler_size=self.reg_roialign_size, timesteps = timesteps)
                else:
                    aug_rois, pred_roi_mask, gt_roi_mask, covered_flag = augment_rois(fg_proposals, matched_gt_boxes, img_h=H, img_w=W, 
                                                                            pooler_size=self.reg_roialign_size, min_expansion=0.4, expand_shortest=True)
                aug_rois = torch.cat([fg_batch_inds, aug_rois], dim=1)
                gt_region_coords = abs_coord_2_region_coord(aug_rois[:, 1:], matched_gt_boxes, self.reg_roialign_size)

                storage = get_event_storage() 
                storage.put_scalar("roi_cover_ratio", covered_flag.sum().item() / covered_flag.numel())
            else:
                reg_bs = len(rois)
                aug_rois, pred_roi_mask, _, _ = augment_rois(rois[:, 1:], None, img_h=H, img_w=W, pooler_size=self.reg_roialign_size, 
                            min_expansion=0.4, expand_shortest=True)
                aug_rois = torch.cat([rois[:, :1], aug_rois], dim=1)
            
            aroi_feats = self.reg_roi_align(patch_tokens, aug_rois) # N x C x K x K
            aroi_feats = aroi_feats.flatten(2) # N x C x K2
            
            bg_aroi_feats = aroi_feats.transpose(-2, -1) @ self.bg_tokens.T # N x K2 x back
            bg_aroi_emb = self.reg_bg_dist_emb(bg_aroi_feats)  # N x K2 x T

            fg_aroi_feats = aroi_feats.transpose(-2, -1) @ class_weights.T # N x K2 x class
            K2 = self.reg_roialign_size ** 2

            if self.training:
                # N x emb x K x k
                bg_aroi_emb = bg_aroi_emb.permute(0, 2, 1).reshape(reg_bs, self.Temb, self.reg_roialign_size, self.reg_roialign_size)
                # N x K2
                # tmp = torch.zeros(reg_bs, num_classes, device=self.device)
                # tmp[torch.arange(reg_bs, device=self.device), fg_class_labels] = 1.0
                # tmp = tmp[..., None]
                # fg_aroi_feats = torch.bmm(fg_aroi_feats, tmp)[:, :, 0]
                fg_aroi_feats = torch.gather(fg_aroi_feats, 2, fg_class_labels[..., None, None].repeat(1, K2, 1))[:, :, 0]

                fg_aroi_emb = distance_embed(fg_aroi_feats, num_pos_feats=self.Tpos_emb) # N x K2 x emb                   
                fg_aroi_emb = self.reg_intra_dist_emb(fg_aroi_emb)
                # N x emb x K x K
                fg_aroi_emb = fg_aroi_emb.permute(0, 2, 1).reshape(reg_bs, self.Temb, 
                                                                self.reg_roialign_size, self.reg_roialign_size)
                # N x (emb*2) x K x K        
                aroi_emb = torch.cat([fg_aroi_emb, bg_aroi_emb], dim=1) 
            else:
                # (NxK2) x class x emb
                fg_aroi_dist_feats = torch.gather(fg_aroi_feats, 2, class_indices[:, None, :].repeat(1, K2, 1)) if sample_class_enabled else fg_aroi_feats
                fg_aroi_emb = distance_embed(fg_aroi_dist_feats.flatten(0, 1), num_pos_feats=self.Tpos_emb) 
                fg_aroi_emb = self.reg_intra_dist_emb(fg_aroi_emb)
                # N x K2 x class x emb
                fg_aroi_emb = fg_aroi_emb.reshape(reg_bs, K2, num_active_classes, -1)
                # (Nxclass) x emb x K x K
                fg_aroi_emb = fg_aroi_emb.permute(0, 2, 3, 1).flatten(0, 1).reshape(reg_bs * num_active_classes, -1, 
                                                self.reg_roialign_size, self.reg_roialign_size)
                
                bg_aroi_emb = bg_aroi_emb.permute(0, 2, 1).reshape(reg_bs, self.Temb, 
                                    self.reg_roialign_size, self.reg_roialign_size)[:, None, :, :, :].repeat(
                                        1, num_active_classes, 1, 1, 1).flatten(0, 1)
                # (Nxclass) x (emb*2) x K x K
                aroi_emb = torch.cat([fg_aroi_emb, bg_aroi_emb], dim=1) 
                # (Nxclass) x K x K
                pred_roi_mask = pred_roi_mask[:, None, :, :].repeat(1, num_active_classes, 1, 1).flatten(0, 1)
            
            masks = [pred_roi_mask[:, None, :, :].float(), ]
            
            num_masks = len(pred_roi_mask)
            # gt_region_coords 
            embedding = aroi_emb

            if not self.training: 
                aug_rois = aug_rois[:, None, :].repeat(1, num_active_classes, 1).flatten(0, 1)
                

            for i, (rp, rp_out) in enumerate([
                            (self.rp1, self.rp1_out), 
                            (self.rp2, self.rp2_out),
                            (self.rp3, self.rp3_out),
                            (self.rp4, self.rp4_out),
                            (self.rp5, self.rp5_out)]):
                all_mask_tensor = torch.cat(masks, dim=1)
                embedding = torch.cat([embedding, all_mask_tensor], dim=1)
                embedding = rp(embedding)
                pred_mask_logits = rp_out(embedding) / 0.1
                masks.insert(0, pred_mask_logits.sigmoid())

                pred_region_coords = self.r2c(pred_mask_logits)
                if self.training:
                    gt_roi_mask = gt_roi_mask.float()

                    loss_dict[f"aux_bce_loss_{i}"] = sigmoid_ce_loss(pred_mask_logits.flatten(1), gt_roi_mask.flatten(1), num_masks)
                    loss_dict[f"aux_dice_loss_{i}"] = dice_loss(pred_mask_logits.flatten(1), gt_roi_mask.flatten(1), num_masks)

                    # l1, giou
                    loss_dict[f'rg_l1_loss_{i}'] = F.l1_loss(pred_region_coords, gt_region_coords)
                    try:
                        loss_dict[f'rg_giou_loss_{i}'] = (1 - torch.diag(generalized_box_iou(
                                        box_cxcywh_to_xyxy(pred_region_coords),
                                        box_cxcywh_to_xyxy(gt_region_coords)))).mean()
                    except Exception as e:
                        print(f'skip exception in giou losses: {e}')

            # pred_region_coords -> final region coords
            pred_abs_boxes = region_coord_2_abs_coord(aug_rois[:, 1:], pred_region_coords, self.reg_roialign_size)
            fg_pred_deltas = pred_deltas = self.box2box_transform.get_deltas    (
                fg_proposals if self.training else rois[:, None, 1:].repeat(1, num_active_classes, 1).flatten(0, 1), pred_abs_boxes)

            if not self.training:
                pred_deltas = pred_deltas.reshape(reg_bs, num_active_classes, 4)
                pred_deltas = pred_deltas.flatten(1)
        else:
            if self.training:
                self.turn_off_box_training()
        
        #%% #! Loss Finalization and Post Processing
        if self.training:
            class_labels = class_labels.long()
            if not self.only_train_mask:
                if sample_class_enabled:
                    bg_indices = class_labels == num_classes
                    fg_indices = class_labels != num_classes

                    class_labels[fg_indices] = (class_indices == class_labels.view(-1, 1)).nonzero()[:, 1]
                    class_labels[bg_indices] = num_active_classes           

                if isinstance(logits, list):
                    _log_classification_stats(logits[-1].detach(), class_labels)

                    for i, l in enumerate(logits):
                        loss = focal_loss(l, class_labels, num_classes=num_active_classes, bg_weight=self.bg_cls_weight)
                        loss_dict[f'focal_loss_{i}'] = loss
                else:
                    _log_classification_stats(logits.detach(), class_labels)
                    loss = focal_loss(logits, class_labels, num_classes=num_active_classes, bg_weight=self.bg_cls_weight)
                    loss_dict['focal_loss'] = loss

            if not self.only_train_mask:
                gt_pred_deltas = self.box2box_transform.get_deltas(
                    fg_proposals,
                    matched_gt_boxes,
                )
                loss_box_reg = smooth_l1_loss(
                    fg_pred_deltas, gt_pred_deltas, self.smooth_l1_beta, reduction="sum"
                )

                box_loss = loss_box_reg / max(class_labels.numel(), 1.0)
                if not torch.isinf(box_loss).any():
                    loss_dict['bbox_loss'] = box_loss
                else:
                    loss_dict['bbox_loss'] = torch.zeros(1, device=self.device)
                
            if self.use_mask:
                loss_dict.update(
                    self.mask_forward(patch_tokens, rois[fg_indices],
                                        class_labels[fg_indices],
                                        class_weights, gt_masks=gt_masks[fg_indices], feature_dict=all_patch_tokens))
            return loss_dict
        else:
            #assert len(proposals) == 1
            image_size = offline_images.tensor.shape[-2:]#proposals[0].image_size
            #print(image_size)

            scores = F.softmax(logits, dim=-1)
            output = {'scores': scores[:, :-1] }

            predict_boxes = self.box2box_transform.apply_deltas(
                pred_deltas, # N, k*4
                rois[:, 1:],
            )

            if self.use_one_shot:
                gt_classes = gt_instances[0].gt_classes
                target_class_ids = torch.unique(gt_classes).tolist()
                all_scores = []
                all_boxes = []

                for target_cid in target_class_ids:
                    indices = (class_indices == target_cid).nonzero()
                    roi_inds = indices[:, 0]
                    cls_inds = indices[:, 1]

                    _scores = torch.zeros(len(roi_inds), self.num_classes + 1, device=self.device)
                    _scores[:, target_cid] = scores[roi_inds, cls_inds]
                    _boxes = predict_boxes.reshape(bs, class_topk, 4)[roi_inds, cls_inds]

                    all_scores.append(_scores)
                    all_boxes.append(_boxes)
                
                if len(all_scores) == 0:
                    return []
                else:
                    scores = torch.cat(all_scores)
                    predict_boxes = torch.cat(all_boxes)
            else:
                if sample_class_enabled:
                    full_scores = torch.zeros(len(scores), num_classes + 1, device=self.device)
                    full_scores.scatter_(1, class_indices, scores)
                    full_scores[:, -1] = scores[:, -1]

                    full_boxes = torch.zeros(len(scores), num_classes, 4, device=self.device)
                    predict_boxes = predict_boxes.view(len(scores), num_active_classes, 4)
                    full_boxes.scatter_(1, class_indices[:, :, None].repeat(1, 1, 4), predict_boxes)
                    full_boxes = full_boxes.flatten(1)

                    # re-assign back
                    scores = full_scores
                    output['scores'] = full_scores[:, :-1]
                    predict_boxes = full_boxes
            
            
            if self.mult_rpn_score:
                rpn_scores = [x.objectness_logits for x in proposals][0]
                rpn_scores[rpn_scores < 0] = 0
                scores = (scores * rpn_scores[:, None]) ** 0.5
            
            instances, _ = fast_rcnn_inference(
                    [predict_boxes],
                    [scores],
                    [image_size],
                    self.test_score_thresh,
                    self.test_nms_thresh,
                    False,
                    "gaussian",
                    0.5,
                    0.01,
                    self.test_topk_per_image,
                    scores_bf_multiply = [scores],
                    vis = False
                ) 

            if self.use_mask:
                instances[0].pred_masks = self.mask_forward(patch_tokens, 
                                                        instances[0].pred_boxes.tensor,
                                                        instances[0].pred_classes, 
                                                        class_weights, feature_dict=all_patch_tokens)

            results = self._postprocess(instances, batched_inputs)
            output['instances'] = results[0]['instances']
            return [output, ]