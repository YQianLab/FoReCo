import torch

from torchvision.ops.boxes import box_area, box_iou
from torch import nn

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

    

def match_gt_to_candidates_unique(gts, gt_classes, candidates, grid_size=7):
    """
    每个 candidate 的每个 7x7 网格最多只允许一个 gt 匹配。
    同时输出对应类别矩阵。

    参数:
        gts: [N,4] 真实框 [x1, y1, x2, y2]
        gt_classes: [N] 真实框的类别（int）
        candidates: [M,4] 候选框 [x1, y1, x2, y2]
        grid_size: 网格大小 (默认7)

    返回:
        selected_flat: [M, grid_size*grid_size] 每个candidate每个格子对应的gt索引，-1表示无匹配
        selected_cls:  [M, grid_size*grid_size] 每个格子对应的gt类别，-1表示无匹配
        selected_mask: [M, grid_size*grid_size] bool，表示该格子是否被gt占用
    """
    N, M = gts.shape[0], candidates.shape[0]
    device = gts.device

    # ---- 中心点与尺寸 ----
    gt_centers = (gts[:, :2] + gts[:, 2:]) / 2  # [N, 2]
    gt_centers_exp = gt_centers[:, None, :]     # [N,1,2]
    gts_exp = gts[:, None, :]                   # [N,1,4]
    candidates_exp = candidates[None, :, :]     # [1,M,4]

    # ---- 判断中心是否在候选框内 ----
    x_in = (gt_centers_exp[..., 0] >= candidates_exp[..., 0]) & (gt_centers_exp[..., 0] <= candidates_exp[..., 2])
    y_in = (gt_centers_exp[..., 1] >= candidates_exp[..., 1]) & (gt_centers_exp[..., 1] <= candidates_exp[..., 3])
    inside_mask = x_in & y_in

    # ---- 计算宽高 ----
    cand_w = candidates_exp[..., 2] - candidates_exp[..., 0]
    cand_h = candidates_exp[..., 3] - candidates_exp[..., 1]
    gt_w = gts_exp[..., 2] - gts_exp[..., 0]
    gt_h = gts_exp[..., 3] - gts_exp[..., 1]

    cell_w = cand_w / grid_size
    cell_h = cand_h / grid_size

    # ---- 大小条件 ----
    size_mask = (gt_w >= 0.5 * cell_w) & (gt_h >= 0.5 * cell_h) & \
                (gt_w <= 2 * cand_w) & (gt_h <= 2 * cand_h)

    # ---- 计算网格坐标 ----
    rel_x = (gt_centers_exp[..., 0] - candidates_exp[..., 0]) / cell_w
    rel_y = (gt_centers_exp[..., 1] - candidates_exp[..., 1]) / cell_h
    grid_x = rel_x.long().clamp(0, grid_size - 1)
    grid_y = rel_y.long().clamp(0, grid_size - 1)
    flat_idx = grid_y * grid_size + grid_x

    # ---- 有效性 ----
    valid_mask = inside_mask & size_mask

    # ---- 初始化输出 ----
    total_cells = grid_size * grid_size
    selected_flat = torch.full((M, total_cells), -1, dtype=torch.long, device=device)
    selected_cls = torch.full((M, total_cells), -1, dtype=torch.long, device=device)
    selected_mask = torch.zeros((M, total_cells), dtype=torch.bool, device=device)
    selected_h = torch.full((M, total_cells), -1, dtype=torch.long, device=device)
    selected_w = torch.full((M, total_cells), -1, dtype=torch.long, device=device)

    # ---- 分配 GT 到 grid ----
    gts_h =  gts[:, 2]  - gts[:, 0] 
    gts_w = gts[:, 3]  - gts[:, 1]
    for gi in range(N):
        for mj in range(M):
            if not valid_mask[gi, mj]:
                continue
            cell = flat_idx[gi, mj].item()
            if selected_mask[mj, cell]:
                continue  # 已被其他gt占用
            selected_flat[mj, cell] = gi
            selected_cls[mj, cell] = gt_classes[gi]
            selected_mask[mj, cell] = True

            eg = gts[gi] 
            eh = gts_h[gi]
            ew = gts_w[gi]
            selected_w[mj, cell] = ew
            selected_h[mj, cell] = eh
            
            

    return selected_flat, selected_cls, selected_mask, selected_w, selected_h

    
class DyCandidateProvider(nn.Module):
    def __init__(self,):
        super().__init__()
        #self.dy_fc_back_class = nn.Linear(self.num_bg_tokens, self.Tbg_emb)
        


    def exec(self, candidates, init_scores, init_scores_bg, objmatrix):
        K = 20
        
        print("exec", candidates.shape, init_scores.shape, init_scores_bg.shape, objmatrix.shape)
        
        B, N, C = init_scores.shape
        topk_scores, topk_class = torch.topk(init_scores, k=K, dim=2)  
        label = objmatrix[...,:1:2]
        
        class_indices = torch.empty_like(topk_class)
        final_scores = torch.empty_like(topk_scores)
        print(1)
        for b in range(B):
            for n in range(N):
                true_cls = label[b, n, 0].item()
                #current_classes = topk_class[b, n].tolist()
                #current_scores = topk_scores[b, n].tolist()
    
                if true_cls != -1 and true_cls not in topk_class[b, n]:
                    #print(true_cls, topk_class[b, n])
                    topk_class[b, n, -1] = true_cls
                    # 删除最低分
                    #current_classes[-1] = true_cls
                    #current_scores.pop(-1)
                    # 真实标签的分数
                    #true_score = float(init_scores[b, n, true_cls])
                    # 插入最前面
                    #current_classes = [true_cls] + current_classes
                    #current_scores = [true_score] + current_scores
                #if true_cls != -1 and true_cls in topk_class[b, n]:
                #    print("ssss", true_cls, topk_class[b, n])
                #class_indices[b, n] = torch.tensor(current_classes, device=init_scores.device)
                #final_scores[b, n] = torch.tensor(current_scores, device=init_scores.device)
                
        print(topk_class.shape)
        #print(label)
        
        
        
        input()
        pass
    def generate_candidates(self, rpn_boxes, gt_instances, image_shape, num_classes = 60):

        rets = []
        all_candidates = []
        for batch, targets_per_image in enumerate(gt_instances):

            gt_boxes = targets_per_image.gt_boxes.tensor
            gt_classes = targets_per_image.gt_classes
            noisegts = generate_candidates_from_gt(gt_boxes)
            
            
            candidates = prepare_noisy_boxes(512-noisegts.shape[0], image_shape)
            candidates = candidates.to(gt_boxes.device)
            candidates = torch.cat([noisegts, candidates], 0)
            #print("noise", noisegts.shape, candidates.shape)
            
            
            selected_flat, selected_cls, selected_mask, selected_w, selected_h= match_gt_to_candidates_unique(gt_boxes, gt_classes, candidates)

            targets = torch.cat([selected_flat[...,None], selected_cls[...,None], selected_w[...,None], selected_h[...,None], ],-1)

            cb = torch.ones(candidates.shape[0],1, device = candidates.device) * batch
            tb = torch.ones(targets.shape[0],targets.shape[1], 1, device = targets.device) * batch
            candidates = torch.cat([cb, candidates],-1)
            targets = torch.cat([tb, targets], -1)
            
            rets.append(targets)
            all_candidates.append(candidates)
            
            
        rets = torch.cat(rets,0)
        all_candidates = torch.cat(all_candidates,0)
        
        
        return  all_candidates, rets
            
    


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

def prepare_noisy_boxes_dy( gt_boxes, image_shape, size = 1):
    noisy_boxes = []
    H, W = image_shape[2:]
    H, W = float(H), float(W)
    i = 0
    box = gt_boxes
    print(i,size)
    while i<size:
        box = box.repeat(5, 1) # duplicate more noisy boxes
        box_ccwh = box_xyxy_to_cxcywh(box) 
        
        diff = torch.zeros_like(box_ccwh)
        diff[:, :2] = box_ccwh[:, 2:] / 2
        diff[:, 2:] = box_ccwh[:, 2:] / 2
        
        rand_sign = (
            torch.randint_like(box_ccwh, low=0, high=2, dtype=torch.float32) * 2.0 - 1.0
        ) 
        rand_part = torch.rand_like(box_ccwh) * rand_sign
        box_ccwh = box_ccwh + torch.mul(rand_part, diff).to(box_ccwh.device) * 1.2
        
        noisy_box = box_cxcywh_to_xyxy(box_ccwh)
        
        noisy_box[:, 0].clamp_(min=0.0, max=W)
        noisy_box[:, 2].clamp_(min=0.0, max=W)
        noisy_box[:, 1].clamp_(min=0.0, max=H)
        noisy_box[:, 3].clamp_(min=0.0, max=H)
        
        noisy_boxes.append(noisy_box)
        i += noisy_box.shape[0]
            
            
    noisy_boxes = torch.cat(noisy_boxes, 0 )
    
    noisy_boxes = noisy_boxes[:size]
    print("noisy_boxes", noisy_boxes.shape)
            
    return noisy_boxes