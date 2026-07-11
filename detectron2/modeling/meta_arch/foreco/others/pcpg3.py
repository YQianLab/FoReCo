
import math
import random
import logging
import numpy as np
from typing import Dict, List, Optional, Tuple
from numpy import pad
import torch
from torch import nnQ
from torch.nn import functional as F
from random import randint
from torch.cuda.amp import autocast

from torchvision.ops import box_iou
from fvcore.nn import smooth_l1_loss

from lib.regionprop import box_xyxy_clamp, box_merge

import warnings
from torchvision.ops import boxes as box_ops

# 忽略所有警告
warnings.filterwarnings("ignore")

import datetime
current_datetime = datetime.datetime.now()


from detectron2.layers import nonzero_tuple

TRAIN_ACTIVE_CLASS =10 #@20
TEST_ACTIVE_CLASS = 10

def subsample_labels(
    labels: torch.Tensor, num_samples: int, positive_fraction: float, bg_label: int
):
    positive = nonzero_tuple((labels != -1) & (labels != bg_label))[0]
    negative = nonzero_tuple(labels == bg_label)[0]
    num_pos = int(num_samples * positive_fraction)
    num_pos = min(positive.numel(), num_pos)
    num_neg = num_samples - num_pos
    num_neg = min(negative.numel(), num_neg)
    perm1 = torch.randperm(positive.numel(), device=positive.device)[:num_pos]
    perm2 = torch.randperm(negative.numel())[:num_neg].to(negative.device) # torch.randperm(negative.numel(), device=negative.device)[:num_neg]
    pos_idx = positive[perm1]
    neg_idx = negative[perm2]
    return pos_idx, neg_idx

def distance_embed(x, temperature = 10000, num_pos_feats = 32, scale=10.0):
    x = x[..., None]
    scale = 2 * math.pi * scale
    dim_t = torch.arange(num_pos_feats)
    dim_t = temperature ** (2 * torch.div(dim_t, 2, rounding_mode="floor") / num_pos_feats)
    sin_x = x * scale / dim_t.to(x.device)
    emb = torch.cat([sin_x[..., 0::2].sin(), sin_x[..., 1::2].cos()], dim=-1)
    return emb # [bs, n_dist, n_emb]
#==============================================================================================================================
class MultiDilatedConv(nn.Module):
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
        
class MultiDilatedConvGroup(nn.Module):
    def __init__(self, channels = 256):
        super().__init__()
        self.main_layers = nn.ModuleList()
        
        for i in range(3):
            self.main_layers.append(MultiDilatedConv(channels))

    def forward(self, x):
        for i in range(len(self.main_layers)):
            x = self.main_layers[i](x)
        
        return x

#ProtoConfProposalGenNet
def batch_nms(topk_proposals, topk_scores, thr, post_num):
    out = []
    for b in range(topk_proposals.size(0)):
        boxes, scores = topk_proposals[b], topk_scores[b]
        keep = box_ops.batched_nms(boxes, scores, torch.zeros_like(scores), thr)
        keep = keep[:post_num]
        out.append(torch.cat([
            torch.full((keep.numel(), 1), b, device=boxes.device, dtype=boxes.dtype),
            boxes[keep]
        ], dim=1))
    return torch.cat(out, 0) if out else torch.empty(0, 5, device=topk_proposals.device)
    

def interpolate(seq, T, mode='linear', force=False):
    # seq: B x C x L
    if (seq.shape[-1] < T) or force:
        return F.interpolate(seq, T, mode=mode) 
    else:
    #     # assume is sorted ascending order
        return seq[:, :, -T:]

class ProtoConfProposalGenNet(nn.Module):
    def __init__(self, anchor_ratios=[(1/2, 1/2), (1, 1), (2, 2)], scales=[16], scale_stride=14):
        super().__init__()
        
        self.anchor_ratios = anchor_ratios 
        self.scales = scales  
        self.scale_stride = scale_stride

        self.num_anchors = len(anchor_ratios) * len(scales)

        self.num_tokens = 128
        
        self.fc_bg_class = nn.Conv2d(530, self.num_tokens, kernel_size=1, stride=1,)
        self.fc_active_class = nn.Linear(self.num_tokens, self.num_tokens) #nn.Conv2d(self.num_tokens, self.num_tokens, kernel_size=1, stride=1,)
        self.fc_tokens = nn.Conv2d(512, self.num_tokens, kernel_size=1, stride=1)
        

        self.proj_feats = nn.Sequential(
             nn.Conv2d(512, 256, kernel_size=1, stride=1,),
             nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),nn.BatchNorm2d(256),nn.ReLU(),
        )

        self.obj_conv = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),nn.BatchNorm2d(256),nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),nn.BatchNorm2d(256),nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),nn.BatchNorm2d(256),nn.ReLU(),
        )
        self.obj_out = nn.Conv2d(256, self.num_anchors, 1)

        self.reg_conv = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),nn.BatchNorm2d(256),nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),nn.BatchNorm2d(256),nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),nn.BatchNorm2d(256),nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),nn.BatchNorm2d(256),nn.ReLU(),
              # [dx, dy, dw, dh]
        )
        self.reg_out = nn.Conv2d(256, 4 * self.num_anchors, 1)

        self.mdcg = MultiDilatedConvGroup()
        self.dcs = DilatedConvolutions()
        
        
        self.dropout = nn.Dropout(p=0.0)

        self.pre_nms_topk = {True: 12000, False: 6000}
        self.post_nms_topk = {True: 2000, False: 1000} 
        
        

    def forward(self, patch_tokens, init_scores, bg_scores, image_shape, batched_inputs=None):
        N, H, W, num_classes = init_scores.shape
        device = init_scores.device

        
        
        if self.training:active_class = TRAIN_ACTIVE_CLASS
        else:active_class = TEST_ACTIVE_CLASS
            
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
        active_feats = distance_embed(active_feats, num_pos_feats = self.num_tokens)
        active_feats = self.fc_active_class(active_feats)
        active_feats = active_feats.permute(0,3,4,1,2)
        active_feats = active_feats.reshape(N*active_class,self.num_tokens,H,W)

        #patch_tokens features
        token_features = self.fc_tokens(self.dcs(patch_tokens))
        
        token_features = token_features.reshape(N, 1, self.num_tokens, H, W).expand(-1, active_class, -1,-1,-1).reshape(N*active_class,  self.num_tokens, H, W)
        

        #other_class features
        indexes = torch.arange(0, num_classes, device=active_feats.device)[None, :].repeat(N, 1)
        other_classes = [] 
        for i in range(active_class):
            cmask = indexes != score_class_indices[:, i].view(-1, 1)
            _ = torch.gather(init_scores, 3,indexes[cmask].view(N , 1, 1, num_classes - 1).expand(-1,H,W,-1))
            other_classes.append(_[..., None]) 
        other_classes = torch.cat(other_classes, dim=-1).permute(0,4,1,2,3).reshape(N*active_class,H*W,-1)
        #other_classes, _ = torch.sort(other_classes, dim=-1) #暂时不适用排序
        other_classes = interpolate(other_classes, self.num_tokens, mode='linear')
        other_classes = other_classes.reshape(N*active_class,H,W,-1).permute(0,3,1,2)
        

        bg_scores = bg_scores.permute(0,3,1,2)
        bg_feats = self.fc_bg_class(bg_scores)
        bg_feats = bg_feats.reshape(N, 1, self.num_tokens, H, W).expand(-1, active_class, -1,-1,-1).reshape(N*active_class,  self.num_tokens, H, W)
        
        feats = torch.cat([active_feats, token_features, other_classes,bg_feats],1)
        feats = self.proj_feats(feats)
        
        feats = self.mdcg(feats)

        pred_obj_score = self.obj_out(self.dropout(self.obj_conv(feats)))
        obj_score = pred_obj_score
        bbox_reg = self.reg_out(self.reg_conv(feats))
        
        anchors = self.prepare_anchors((H, W)).to(device)
        anchors = anchors.reshape(-1, 4)
        obj_score = obj_score.permute(0,2,3,1).reshape(N,active_class, H*W*self.num_anchors)
        bbox_reg = bbox_reg.permute(0,2,3,1).reshape(N,active_class, H*W*self.num_anchors, 4)
        pred_boxes = self.apply_reg_to_anchor(bbox_reg, anchors)
        
        if self.training:
            batch_cls_labels, batch_reg_labels = [], []
            for batch in range(N):
                gts = torch.cat([batched_inputs[batch]['instances'].gt_classes[:, None],
                          batched_inputs[batch]['instances'].gt_boxes.tensor],-1).to(device)
                match_iou = box_iou(gts[:, 1:]/self.scale_stride, anchors)
                active_cls_labels, active_reg_labels = [], []
                for active in range(active_class):
                    cs, rs = -1 * torch.ones(anchors.shape[0]).to(anchors.device), torch.zeros(anchors.shape[0], 4).to(anchors.device)
                    cind = score_class_indices[batch, active]
                    gt_active_index = torch.where(cind==gts[:,0])
                    
                    active_gts = gts[gt_active_index]
                    active_match_iou = match_iou[gt_active_index]
                    if active_gts.shape[0]==0:
                        active_cls_labels.append(cs[None,...])
                        active_reg_labels.append(rs[None,...])
                        continue
                    active_match_iou = active_match_iou.permute(1,0)
                    bpos_idx = active_match_iou>0.7
                    uni_idx = (active_match_iou.argmax(0), torch.arange(active_gts.shape[0]))
                    bpos_idx[uni_idx] = True
                    aidx, gidx = torch.where(bpos_idx==True)
                    bneg_idx = torch.where(active_match_iou.max(1)[0]<0.001)
                    cs[bneg_idx]= 0
                    cs[aidx] = 1
                    rs[aidx] = active_gts[gidx,1:]/self.scale_stride
                    active_cls_labels.append(cs[None,...])
                    active_reg_labels.append(rs[None,...])
                
                active_cls_labels, active_reg_labels = torch.cat(active_cls_labels, 0), torch.cat(active_reg_labels,0)
                batch_cls_labels.append(active_cls_labels[None,...])
                batch_reg_labels.append(active_reg_labels[None,...])
            batch_cls_labels, batch_reg_labels = torch.cat(batch_cls_labels, 0).reshape(-1,), torch.cat(batch_reg_labels,0).reshape(-1, 4)
            pos_idx, neg_idx = subsample_labels(batch_cls_labels, 256, 1/2, bg_label = 0)
            
            gt_labels = torch.zeros(batch_cls_labels.shape[0]).to(batch_cls_labels.device)
            gt_labels.fill_(-1)
            gt_labels.scatter_(0, pos_idx, 1)
            gt_labels.scatter_(0, neg_idx, 0)
            obj_score, bbox_reg = obj_score.reshape(-1), bbox_reg.reshape(-1,4)
            valid_mask = gt_labels >= 0
            objectness_loss = F.binary_cross_entropy_with_logits(
                obj_score[valid_mask],
                gt_labels[valid_mask].to(torch.float32),
                reduction="mean",
            )
            ab_anchors = torch.cat([anchors] * N * active_class,0)
            
            gt_delta = self.encode_gt_to_delta(ab_anchors[pos_idx], batch_reg_labels[pos_idx], )
            pos_mask = gt_labels == 1
            num_pos_anchors = pos_mask.sum().item()
            if num_pos_anchors != 0:localization_loss = smooth_l1_loss(bbox_reg[pos_idx],gt_delta,beta=0.0,reduction="mean",)
            else:localization_loss = smooth_l1_loss(bbox_reg[pos_idx],gt_delta,beta=0.0,reduction="mean",) * torch.tensor(0.0, device=device)
            
        
        with torch.no_grad():
            pred_obj_score = pred_obj_score.permute(0,2,3,1).reshape(N, active_class*H*W*self.num_anchors) 
            pred_boxes = pred_boxes.reshape(N, active_class*H*W*self.num_anchors, 4) 
            batch_idx = torch.arange(N, device=device)
            num_pre_prposals = min(H*W*self.num_anchors, self.pre_nms_topk[self.training])
            topk_scores, topk_idx = pred_obj_score.topk(num_pre_prposals, dim=1)
            topk_proposals = pred_boxes[batch_idx[:, None], topk_idx] 
            proposals = batch_nms(topk_proposals, topk_scores, 0.7, self.post_nms_topk[self.training])
            proposals = proposals * self.scale_stride
            Hi, Wi = image_shape
            proposals[:, 1].clamp_(min=0.0, max=Wi)
            proposals[:, 3].clamp_(min=0.0, max=Wi)
            proposals[:, 2].clamp_(min=0.0, max=Hi)
            proposals[:, 4].clamp_(min=0.0, max=Hi)
            proposals = proposals[(proposals[:, 3] > proposals[:, 1]) & (proposals[:, 4] > proposals[:, 2])]
            
        
        if not self.training:
            return proposals
        else:
            return objectness_loss, localization_loss, proposals
            
    def prepare_anchors(self, image_shape):
        H, W = image_shape
        
        shift_x, shift_y = (torch.arange(W,) + 0.5), (torch.arange(H,) + 0.5)
        grid_y, grid_x = torch.meshgrid(shift_y, shift_x, indexing='ij')
        anchors = []
        for scale in self.scales:
            for ratio in self.anchor_ratios:
                anchor_w, anchor_h = scale * ratio[0], scale * ratio[1]
                anchors.append(torch.stack([grid_x - anchor_w / 2,grid_y - anchor_h / 2,grid_x + anchor_w / 2,grid_y + anchor_h / 2], dim=-1)[...,None, :])
        anchors = torch.cat(anchors, dim=-2)  # [num_anchors, H, W, 4]
        return anchors


    def encode_gt_to_delta(self, anchor, gt_box):
    
        ax1, ay1, ax2, ay2 = anchor[..., 0], anchor[..., 1], anchor[..., 2], anchor[..., 3]
        gx1, gy1, gx2, gy2 = gt_box[..., 0], gt_box[..., 1], gt_box[..., 2], gt_box[..., 3]
        
        aw, ah = (ax2 - ax1).clamp(min=1e-6), (ay2 - ay1).clamp(min=1e-6)
        axc, ayc = ax1 + 0.5 * aw, ay1 + 0.5 * ah
        
        gw, gh = (gx2 - gx1).clamp(min=1e-6), (gy2 - gy1).clamp(min=1e-6)
        gxc, gyc = gx1 + 0.5 * gw, gy1 + 0.5 * gh
        
        dx, dy = (gxc - axc) / aw, (gyc - ayc) / ah
        dw, dh = torch.log(gw / aw), torch.log(gh / ah)
    
        delta = torch.stack([dx, dy, dw, dh], dim=-1)
        return delta
    
    def apply_reg_to_anchor(self, box_reg, anchor):
        anchor = anchor.unsqueeze(0)
        ax1, ay1, ax2, ay2 = anchor[..., 0], anchor[..., 1], anchor[..., 2], anchor[..., 3]
        aw, ah, = ax2 - ax1, ay2 - ay1, 
        axc, ayc  = ax1 + 0.5 * aw, ay1 + 0.5 * ah
        dx, dy = box_reg[..., 0], box_reg[..., 1],
        dw, dh  = box_reg[..., 2], box_reg[..., 3]
        
        px, py, pw, ph = axc + dx * aw, ayc + dy * ah, aw * torch.exp(dw), ah * torch.exp(dh)
        x1, y1, x2, y2 = px - pw * 0.5, py - ph * 0.5, px + pw * 0.5, py + ph * 0.5
        pred_box = torch.stack([x1, y1, x2, y2], dim=-1)
        return pred_box
        
    


class DilatedConvolutions(nn.Module):

    def __init__(self,):
        super(DilatedConvolutions, self).__init__()
        # fmt: off
        
        self.in_channels = 1024
        self.encoder_channels = 512
        self.block_mid_channels = 128
        self.num_residual_blocks = 4
        self.block_dilations = [2,4,6,8]
        # fmt: on
        assert len(self.block_dilations) == self.num_residual_blocks

        # init
        self._init_layers()
        self._init_weight()

    def _init_layers(self):
        self.lateral_conv = nn.Conv2d(self.in_channels,
                                      self.encoder_channels,
                                      kernel_size=1)
        self.lateral_norm = nn.BatchNorm2d(self.encoder_channels)
        self.fpn_conv = nn.Conv2d(self.encoder_channels,
                                  self.encoder_channels,
                                  kernel_size=3,
                                  padding=1)
        self.fpn_norm = nn.BatchNorm2d(self.encoder_channels)
        encoder_blocks = []
        for i in range(self.num_residual_blocks):
            dilation = self.block_dilations[i]
            encoder_blocks.append(
                Bottleneck(
                    self.encoder_channels,
                    self.block_mid_channels,
                    dilation=dilation,
                )
            )
        self.dilated_encoder_blocks = nn.Sequential(*encoder_blocks)

    def _init_weight(self):
        for m in self.dilated_encoder_blocks.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.constant_(m.bias, 0)

            if isinstance(m, (nn.GroupNorm, nn.BatchNorm2d, nn.SyncBatchNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        out = self.lateral_norm(self.lateral_conv(feature))
        out = self.fpn_norm(self.fpn_conv(out))
        return self.dilated_encoder_blocks(out)


class Bottleneck(nn.Module):

    def __init__(self,
                 in_channels: int = 512,
                 mid_channels: int = 128,
                 dilation: int = 1,):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=1, padding=0),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(),)
        self.conv2 = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels,
                      kernel_size=3, padding=dilation, dilation=dilation),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(),)
        self.conv3 = nn.Sequential(
            nn.Conv2d(mid_channels, in_channels, kernel_size=1, padding=0),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(),)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.conv3(out)
        out = out + identity
        return out