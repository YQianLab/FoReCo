import os
from PIL import Image

# =========================
# 路径设置
# =========================
folder1 = r"./coco_output_def"   # 第一个文件夹
folder2 = r"./coco_output"   # 第二个文件夹
output_folder = r"./output_concat"

# 中间留白高度（像素）
gap = 20

# 留白颜色，白色
gap_color = (255, 255, 255)

# 支持的图片格式
valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

os.makedirs(output_folder, exist_ok=True)


def is_image_file(filename):
    return os.path.splitext(filename)[1].lower() in valid_exts


# 获取两个文件夹中的图片文件名
files1 = {f for f in os.listdir(folder1) if is_image_file(f)}
files2 = {f for f in os.listdir(folder2) if is_image_file(f)}

# 找到同时存在于两个文件夹中的同名文件
common_files = sorted(files1 & files2)

print(f"共找到 {len(common_files)} 对同名图片。")

for name in common_files:
    path1 = os.path.join(folder1, name)
    path2 = os.path.join(folder2, name)

    try:
        img1 = Image.open(path1).convert("RGB")
        img2 = Image.open(path2).convert("RGB")

        # 统一宽度：取两者最大宽度
        max_width = max(img1.width, img2.width)

        # 如果宽度不同，按原比例缩放
        if img1.width != max_width:
            new_h1 = int(img1.height * max_width / img1.width)
            img1 = img1.resize((max_width, new_h1), Image.LANCZOS)

        if img2.width != max_width:
            new_h2 = int(img2.height * max_width / img2.width)
            img2 = img2.resize((max_width, new_h2), Image.LANCZOS)

        # 创建拼接后的大图
        total_height = img1.height + gap + img2.height
        canvas = Image.new("RGB", (max_width, total_height), gap_color)

        # 粘贴上下两张图
        canvas.paste(img1, (0, 0))
        canvas.paste(img2, (0, img1.height + gap))

        # 保存
        save_path = os.path.join(output_folder, name)
        canvas.save(save_path)

        print(f"已保存: {save_path}")

    except Exception as e:
        print(f"处理失败 {name}: {e}")

print("处理完成。")