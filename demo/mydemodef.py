import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
torch.set_grad_enabled(False)
import numpy as np
import fire
import os.path as osp
from detectron2.config import get_cfg
import detectron2.data.transforms as T
import detectron2.data.detection_utils as utils
from tools.train_net import Trainer, DetectionCheckpointer
from glob import glob

import torchvision as tv
#from torchvision.utils import draw_bounding_boxes
from torchvision.transforms.functional import to_pil_image
import matplotlib.pyplot as plt

import matplotlib.colors
import seaborn as sns
import torchvision.ops as ops
from torchvision.ops import box_area, box_iou
import random

import collections
from tqdm import tqdm
import math
import pathlib
import warnings
from itertools import repeat
from types import FunctionType
from typing import Any, BinaryIO, List, Optional, Tuple, Union

from PIL import Image, ImageColor, ImageDraw, ImageFont
from copy import copy

import warnings
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np
import torch


def _generate_color_palette(num_colors: int) -> List[Tuple[int, int, int]]:
    """生成一组较容易区分的 RGB 颜色"""
    base_colors = [
        (255, 56, 56),
        (255, 157, 151),
        (255, 112, 31),
        (255, 178, 29),
        (207, 210, 49),
        (72, 249, 10),
        (146, 204, 23),
        (61, 219, 134),
        (26, 147, 52),
        (0, 212, 187),
        (44, 153, 168),
        (0, 194, 255),
        (52, 69, 147),
        (100, 115, 255),
        (0, 24, 236),
        (132, 56, 255),
        (82, 0, 133),
        (203, 56, 255),
        (255, 149, 200),
        (255, 55, 199),
    ]
    return [base_colors[i % len(base_colors)] for i in range(num_colors)]
def _parse_color(
    color: Union[str, Tuple[int, int, int], List[int]]
) -> Tuple[int, int, int]:
    """将颜色统一解析为 RGB"""

    if isinstance(color, (tuple, list)):
        if len(color) != 3:
            raise ValueError(f"Color must have 3 elements, got {color}")
        return tuple(int(c) for c in color)

    if isinstance(color, str):
        color = color.strip()

        # 1) 支持 hex 颜色：#RRGGBB
        if color.startswith("#"):
            hex_color = color[1:]
            if len(hex_color) != 6:
                raise ValueError(f"Invalid hex color: {color}")
            try:
                return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
            except ValueError:
                raise ValueError(f"Invalid hex color: {color}")

        # 2) 支持常见颜色名
        color_map = {
            "red": (255, 0, 0),
            "green": (0, 255, 0),
            "blue": (0, 0, 255),
            "yellow": (255, 255, 0),
            "cyan": (0, 255, 255),
            "magenta": (255, 0, 255),
            "white": (255, 255, 255),
            "black": (0, 0, 0),
            "orange": (255, 165, 0),
            "purple": (128, 0, 128),
            "gray": (128, 128, 128),
            "grey": (128, 128, 128),
        }
        color_lower = color.lower()
        if color_lower in color_map:
            return color_map[color_lower]

        raise ValueError(f"Unsupported color string: {color}")

    raise TypeError(f"Unsupported color type: {type(color)}")


def _rgb_to_bgr(color: Tuple[int, int, int]) -> Tuple[int, int, int]:
    return (color[2], color[1], color[0])


def _get_text_scale_from_font_size(font_size: Optional[int]) -> float:
    """
    将类似 PIL 的 font_size 近似映射到 OpenCV 的 fontScale。
    这个映射不是严格等价，但视觉上比较接近。
    """
    if font_size is None:
        font_size = 20
    return max(font_size / 30.0, 0.3)


def draw_bounding_boxes_opencv(
    image: torch.Tensor,
    boxes: torch.Tensor,
    labels: Optional[List[str]] = None,
    colors: Optional[
        Union[List[Union[str, Tuple[int, int, int]]], str, Tuple[int, int, int]]
    ] = None,
    fill: bool = False,
    width: int = 2,
    font: Optional[str] = None,
    font_size: Optional[int] = 20,
) -> torch.Tensor:
    if not isinstance(image, torch.Tensor):
        raise TypeError(f"Tensor expected, got {type(image)}")
    if image.dtype != torch.uint8:
        raise ValueError(f"Tensor uint8 expected, got {image.dtype}")
    if image.dim() != 3:
        raise ValueError("Pass individual images, not batches")
    if image.size(0) not in {1, 3}:
        raise ValueError("Only grayscale and RGB images are supported")
    if boxes.numel() > 0 and ((boxes[:, 0] > boxes[:, 2]).any() or (boxes[:, 1] > boxes[:, 3]).any()):
        raise ValueError(
            "Boxes need to be in (xmin, ymin, xmax, ymax) format."
        )

    num_boxes = boxes.shape[0]
    if num_boxes == 0:
        warnings.warn("boxes doesn't contain any box. No box was drawn")
        return image

    if labels is None:
        labels = [None] * num_boxes
    elif len(labels) != num_boxes:
        raise ValueError(
            f"Number of boxes ({num_boxes}) and labels ({len(labels)}) mismatch."
        )

    if colors is None:
        colors = _generate_color_palette(num_boxes)
    elif isinstance(colors, list):
        if len(colors) < num_boxes:
            raise ValueError(
                f"Number of colors ({len(colors)}) is less than number of boxes ({num_boxes})."
            )
    else:
        colors = [colors] * num_boxes

    colors = [_parse_color(c) for c in colors]

    # 灰度转 RGB
    if image.size(0) == 1:
        image = image.repeat(3, 1, 1)

    # Torch [C,H,W] -> numpy [H,W,C], 当前是 RGB
    ndarr = image.permute(1, 2, 0).cpu().numpy().copy()

    # OpenCV 使用 BGR，所以先转 BGR 再绘制
    img_to_draw = cv2.cvtColor(ndarr, cv2.COLOR_RGB2BGR)

    img_h, img_w = img_to_draw.shape[:2]
    img_boxes = boxes.to(torch.int64).cpu().tolist()

    font_face = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = _get_text_scale_from_font_size(font_size)
    text_thickness = max(1, width)
    line_type = cv2.LINE_AA

    # 尝试启用 cv2.freetype（可支持 TTF 字体）
    ft2 = None
    use_freetype = False
    if font is not None and hasattr(cv2, "freetype"):
        try:
            ft2 = cv2.freetype.createFreeType2()
            ft2.loadFontData(fontFileName=font, id=0)
            use_freetype = True
        except Exception:
            warnings.warn(
                "Failed to load TTF font with cv2.freetype, fallback to OpenCV default font."
            )

    for bbox, color_rgb, label in zip(img_boxes, colors, labels):
        x1, y1, x2, y2 = [int(v) for v in bbox]
        x1 = max(0, min(x1, img_w - 1))
        y1 = max(0, min(y1, img_h - 1))
        x2 = max(0, min(x2, img_w - 1))
        y2 = max(0, min(y2, img_h - 1))

        color_bgr = _rgb_to_bgr(color_rgb)

        # fill=True 时先画半透明填充
        if fill:
            overlay = img_to_draw.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color_bgr, thickness=-1)
            alpha = 0.25
            img_to_draw = cv2.addWeighted(overlay, alpha, img_to_draw, 1 - alpha, 0)

        # 外框
        cv2.rectangle(img_to_draw, (x1, y1), (x2, y2), color_bgr, thickness=width, lineType=line_type)

        if label is not None:
            label = str(label)

            if use_freetype:
                # freetype 的 font_size 更接近真正像素高度
                text_height_px = font_size if font_size is not None else 20

                # 估算文字尺寸
                ((text_w, text_h), baseline) = cv2.getTextSize(
                    label, font_face, font_scale, text_thickness
                )
                # 如果想更精确，只能实际依赖 freetype 的渲染接口，这里采用近似
                text_h = max(text_h, text_height_px)
            else:
                (text_w, text_h), baseline = cv2.getTextSize(
                    label, font_face, font_scale, text_thickness
                )

            pad = max(2, width)
            bg_x1 = x1
            bg_y2 = y1
            bg_y1 = y1 - text_h - baseline - 2 * pad

            # 如果上方放不下，就放框内顶部
            if bg_y1 < 0:
                bg_y1 = y1
                bg_y2 = y1 + text_h + baseline + 2 * pad
                text_org = (bg_x1 + pad, bg_y2 - baseline - pad)
            else:
                text_org = (bg_x1 + pad, bg_y2 - baseline - pad)

            bg_x2 = min(bg_x1 + text_w + 2 * pad, img_w - 1)

            cv2.rectangle(
                img_to_draw,
                (bg_x1, bg_y1),
                (bg_x2, bg_y2),
                color_bgr,
                thickness=-1,
                lineType=line_type,
            )

            # 文本颜色：默认黑字，如果背景太暗则用白字
            r, g, b = color_rgb
            brightness = 0.299 * r + 0.587 * g + 0.114 * b
            text_color_bgr = (0, 0, 0) if brightness > 160 else (255, 255, 255)

            if use_freetype:
                ft2.putText(
                    img_to_draw,
                    label,
                    text_org,
                    fontHeight=font_size if font_size is not None else 20,
                    color=text_color_bgr,
                    thickness=text_thickness,
                    line_type=line_type,
                    bottomLeftOrigin=False,
                )
            else:
                cv2.putText(
                    img_to_draw,
                    label,
                    text_org,
                    font_face,
                    font_scale,
                    text_color_bgr,
                    thickness=text_thickness,
                    lineType=line_type,
                )

    # BGR -> RGB
    out = cv2.cvtColor(img_to_draw, cv2.COLOR_BGR2RGB)

    return torch.from_numpy(out).permute(2, 0, 1).to(dtype=torch.uint8)
    
CLASSES = (
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
    'fire hydrant',
    'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra',
    'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite',
    'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup', 'fork',
    'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza',
    'donut',
    'cake', 'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote',
    'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase',
    'scissors',
    'teddy bear', 'hair drier', 'toothbrush')

def filter_boxes(instances, threshold=0.0):
    indexes = instances.scores >= threshold
    if indexes.sum() < 0:
        print("no instance")
        return None, None, None 
    boxes = instances.pred_boxes.tensor[indexes, :]
    pred_classes = instances.pred_classes[indexes]
    return boxes, pred_classes, instances.scores[indexes]


def assign_colors(pred_classes, label_names, seed=1):
    all_classes = torch.unique(pred_classes).tolist()
    all_classes = list(set([label_names[ci] for ci in all_classes]))
    colors = list(sns.color_palette("hls", len(all_classes)).as_hex())
    random.seed(seed)
    random.shuffle(colors)
    class2color = {}
    for cname, hx in zip(all_classes, colors):
        class2color[cname] = hx
    colors = [class2color[label_names[cid]] for cid in pred_classes.tolist()]
    return colors

def draw_bounding_boxes(
    image: torch.Tensor,
    boxes: torch.Tensor,
    labels: Optional[List[str]] = None,
    colors: Optional[Union[List[Union[str, Tuple[int, int, int]]], str, Tuple[int, int, int]]] = None,
    fill: Optional[bool] = False,
    width: int = 2,
    font: Optional[str] = None,
    font_size: Optional[int] = 20,
) -> torch.Tensor:
    # if not torch.jit.is_scripting() and not torch.jit.is_tracing():
    #     _log_api_usage_once(draw_bounding_boxes)
    '''
    if not isinstance(image, torch.Tensor):
        raise TypeError(f"Tensor expected, got {type(image)}")
    elif image.dtype != torch.uint8:
        raise ValueError(f"Tensor uint8 expected, got {image.dtype}"
    elif image.dim() != 3:
        raise ValueError("Pass individual images, not batches")
    elif image.size(0) not in {1, 3}:
        raise ValueError("Only grayscale and RGB images are supported")
    elif (boxes[:, 0] > boxes[:, 2]).any() or (boxes[:, 1] > boxes[:, 3]).any():
        raise ValueError(
            "Boxes need to be in (xmin, ymin, xmax, ymax) format. Use torchvision.ops.box_convert to convert them"
        )
    '''
    num_boxes = boxes.shape[0]

    if num_boxes == 0:
        warnings.warn("boxes doesn't contain any box. No box was drawn")
        return image

    if labels is None:
        labels: Union[List[str], List[None]] = [None] * num_boxes  # type: ignore[no-redef]
    elif len(labels) != num_boxes:
        raise ValueError(
            f"Number of boxes ({num_boxes}) and labels ({len(labels)}) mismatch. Please specify labels for each box."
        )

    if colors is None:
        colors = _generate_color_palette(num_boxes)
    elif isinstance(colors, list):
        if len(colors) < num_boxes:
            raise ValueError(f"Number of colors ({len(colors)}) is less than number of boxes ({num_boxes}). ")
    else:  # colors specifies a single color for all boxes
        colors = [colors] * num_boxes

    colors = [(ImageColor.getrgb(color) if isinstance(color, str) else color) for color in colors]

    if font is None:
        if font_size is not None:
            warnings.warn("Argument 'font_size' will be ignored since 'font' is not set.")
        txt_font = ImageFont.load_default()
    else:
        txt_font = ImageFont.truetype(font=font, size=font_size)
    txt_font = ImageFont.truetype( "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size=30)
    # Handle Grayscale images
    if image.size(0) == 1:
        image = torch.tile(image, (3, 1, 1))

    ndarr = image.permute(1, 2, 0).cpu().numpy()
    img_to_draw = Image.fromarray(ndarr)
    img_boxes = boxes.to(torch.int64).tolist()

    if fill:
        draw = ImageDraw.Draw(img_to_draw, "RGBA")
    else:
        draw = ImageDraw.Draw(img_to_draw)

    for bbox, color, label in zip(img_boxes, colors, labels):  # type: ignore[arg-type]
        if fill:
            fill_color = color + (100,)
            draw.rectangle(bbox, width=width, outline=color, fill=fill_color)
        else:
            draw.rectangle(bbox, width=width, outline=color)

        if label is not None:
            margin = width + 1
            label_pos = (bbox[0] + margin, bbox[1] + margin)
            textbox = draw.textbbox(label_pos, label, font=txt_font)
            draw.rectangle(textbox, fill=color)
            draw.text(label_pos, label, font=font, fill="black")

    return torch.from_numpy(np.array(img_to_draw)).permute(2, 0, 1).to(dtype=torch.uint8)

def list_replace(lst, old=1, new=10):
    """replace list elements (inplace)"""
    i = -1
    lst = copy(lst)
    try:
        while True:
            i = lst.index(old, i + 1)
            lst[i] = new
    except ValueError:
        pass
    return lst


def main(
        config_file="configs/few-shot/vitl_shot10.yaml", 
        rpn_config_file="configs/RPN/rpn_R_50_C4_1x.yaml",
        model_path="output/train/few-shot/shot-10/vitl/def/model_final.pth", 

        image_dir='datasets/coco/val2017', 
        output_dir='demo/choose+def', 
        category_space=None,
        device='cuda:7',
        overlapping_mode=True,
        topk=7,
        output_pth=False,
        threshold=0.45
    ):
    assert osp.abspath(image_dir) != osp.abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    config = get_cfg()
    config.merge_from_file(config_file)
    config.DE.OFFLINE_RPN_CONFIG = rpn_config_file
    config.DE.TOPK = topk
    #config.MODEL.MASK_ON = True

    config.freeze()
    
    augs = utils.build_augmentation(config, False)
    augmentations = T.AugmentationList(augs) 

    # building models
    model = Trainer.build_model(config).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device)['model'])
    model.eval()
    model = model.to(device)

    #if category_space is not None:
    #    category_space = torch.load(category_space)
    #    print(category_space)
    #    model.label_names = category_space['label_names']
    #    model.test_class_weight = category_space['prototypes'].to(device)
        
    label_names =  model.label_names
    if 'mini soccer' in label_names: # for YCB
        label_names = list_replace(label_names, old='mini soccer', new='ball')

    for i, img_file in tqdm(enumerate(glob(osp.join(image_dir, '*')))):
        base_filename = osp.splitext(osp.basename(img_file))[0]
        if base_filename not in ['000000078170', '000000026926','000000020553', '000000090631']:continue

        dataset_dict = {}
        image = utils.read_image(img_file, format="RGB")
        dataset_dict["height"], dataset_dict["width"] = image.shape[0], image.shape[1]

        aug_input = T.AugInput(image)
        augmentations(aug_input)
        dataset_dict["image"] = torch.as_tensor(np.ascontiguousarray(aug_input.image.transpose(2, 0, 1))).to(device)

        batched_inputs = [dataset_dict]

        output = model(batched_inputs)[0]
        output['label_names'] = model.label_names
        if output_pth:
            torch.save(output, osp.join(output_dir, base_filename + '.pth'))

        # visualize output
        instances = output['instances']
        boxes, pred_classes, scores = filter_boxes(instances, threshold=threshold)
        if boxes == None: continue

        if overlapping_mode:
            # remove some highly overlapped predictions
            mask = box_area(boxes) >= 400
            boxes = boxes[mask]
            pred_classes = pred_classes[mask]
            scores = scores[mask]
            mask = ops.nms(boxes, scores, 0.3)
            boxes = boxes[mask]
            pred_classes = pred_classes[mask]
            areas = box_area(boxes)
            indexes = list(range(len(pred_classes)))
            for c in torch.unique(pred_classes).tolist():
                box_id_indexes = (pred_classes == c).nonzero().flatten().tolist()
                for i in range(len(box_id_indexes)):
                    for j in range(i+1, len(box_id_indexes)):
                        bid1 = box_id_indexes[i]
                        bid2 = box_id_indexes[j]
                        arr1 = boxes[bid1].cpu().numpy()
                        arr2 = boxes[bid2].cpu().numpy()
                        a1 = np.prod(arr1[2:] - arr1[:2])
                        a2 = np.prod(arr2[2:] - arr2[:2])
                        top_left = np.maximum(arr1[:2], arr2[:2]) # [[x, y]]
                        bottom_right = np.minimum(arr1[2:], arr2[2:]) # [[x, y]]
                        wh = bottom_right - top_left
                        ia = wh[0].clip(0) * wh[1].clip(0)
                        if ia >= 0.9 * min(a1, a2): # same class overlapping case, and larger one is much larger than small
                            if a1 >= a2:
                                if bid2 in indexes:
                                    indexes.remove(bid2)
                            else:
                                if bid1 in indexes:
                                    indexes.remove(bid1)

            boxes = boxes[indexes]
            pred_classes = pred_classes[indexes]
        colors = assign_colors(pred_classes, label_names, seed=4)
        output = to_pil_image(draw_bounding_boxes_opencv(torch.as_tensor(image).permute(2, 0, 1), boxes, labels=[CLASSES[cid] for cid in pred_classes.tolist()], colors=colors,),)
        output.save(osp.join(output_dir, base_filename + '.out.jpg'))
        


if __name__ == "__main__":
    fire.Fire(main)