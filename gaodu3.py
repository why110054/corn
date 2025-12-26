import pyrealsense2 as rs
import numpy as np
import cv2
import torch
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont
from sort import Sort  # 导入SORT跟踪器
import os  # 用于创建文件夹

# ------------------ 最终版的读取+检测配置参数 --------------------
bag_file = r"D:\ultralytics-yolo11-main\20250722_130949.bag"
model_path = r"D:\\ultralytics-yolo11-main\\best.pt"
CAMERA_HEIGHT = 0.75  # 相机离地高度（米）

# ------------------ 初始化 YOLO -----------------
model = YOLO(model_path)
model.to('cuda' if torch.cuda.is_available() else 'cpu')  # 显式指定设备

# ------------------ 初始化SORT -------------------
tracker = Sort(max_age=5, min_hits=3, iou_threshold=0.3)  # 创建SORT跟踪器

# ------------------ 中文字体 -------------------
try:
    font = ImageFont.truetype("simhei.ttf", 20)
except:
    font = ImageFont.load_default()


def cv2AddChineseText(img, text, position, textColor=(255, 255, 255), textSize=20):
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    draw.text(position, text, font=font, fill=textColor)
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


# ------------------ 读取bag文件 -----------------
pipeline = rs.pipeline()
config = rs.config()
config.enable_device_from_file(bag_file, repeat_playback=False)

# 启动管道前设置相机参数
profile = pipeline.start(config)

# 获取颜色传感器
color_sensor = profile.get_device().first_color_sensor()

# 不设置曝光和白平衡，因为它们是只读的
align = rs.align(rs.stream.color)

depth_sensor = profile.get_device().first_depth_sensor()
depth_scale = depth_sensor.get_depth_scale()


def get_cloud_centroid_height(depth_frame, box, camera_height):
    point_cloud = []
    depth_intrin = depth_frame.profile.as_video_stream_profile().intrinsics
    h, w = depth_frame.get_height(), depth_frame.get_width()

    x_start = max(0, min(w - 1, box[0] + 5))
    x_end = max(0, min(w - 1, box[2] - 5))
    y_start = max(0, min(h - 1, box[1] + 5))
    y_end = max(0, min(h - 1, box[3] - 5))

    for x in np.linspace(x_start, x_end, num=15):
        for y in np.linspace(y_start, y_end, num=15):
            depth = depth_frame.get_distance(int(x), int(y))
            if 0.3 < depth < 3.0:
                point_3d = rs.rs2_deproject_pixel_to_point(depth_intrin, [x, y], depth)
                point_cloud.append(point_3d)

    if len(point_cloud) < 10:
        return None

    y_coords = np.array(point_cloud)[:, 1]
    q1, q3 = np.percentile(y_coords, [25, 75])
    iqr = q3 - q1
    valid_points = y_coords[(y_coords > q1 - 1.5 * iqr) & (y_coords < q3 + 1.5 * iqr)]

    if len(valid_points) == 0:
        return None

    return camera_height - np.median(valid_points)


# ------------------- 主循环 -------------------
frame_count = 0
try:
    while True:
        frames = pipeline.wait_for_frames()
        aligned_frames = align.process(frames)
        color_frame = aligned_frames.get_color_frame()
        depth_frame = aligned_frames.get_depth_frame()

        if not color_frame or not depth_frame:
            continue

        # 获取 color_image 并确保是 BGR 格式
        color_image = np.asanyarray(color_frame.get_data())

        # 确保从RGB转换到BGR
        color_image = cv2.cvtColor(color_image, cv2.COLOR_RGB2BGR)

        # 调试：确认颜色格式是否正确
        print(f"Color image shape: {color_image.shape}")

        results = model(color_image)

        detections = []
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                score = box.conf[0].cpu().numpy() if hasattr(box.conf[0], 'cpu') else box.conf[0]
                detections.append([x1, y1, x2, y2, score])

        # 将检测结果传递给 SORT 跟踪器
        detections = np.array(detections)
        if detections.shape[0] > 0:
            tracked_objects = tracker.update(detections)
        else:
            tracked_objects = np.empty((0, 5))  # 无检测时返回空数组

        for obj in tracked_objects:
            x1, y1, x2, y2, obj_id = map(int, obj)

            # 获取物体的地面高度
            ground_height = get_cloud_centroid_height(depth_frame, [x1, y1, x2, y2], CAMERA_HEIGHT)

            # 绘制边界框和ID
            cv2.rectangle(color_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            id_text = f'ID: {obj_id}'
            color_image = cv2AddChineseText(color_image, id_text, (x1, y1 - 60), (0, 255, 0))

            # 如果能够计算出高度，显示高度
            if ground_height is not None:
                center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
                cv2.circle(color_image, (center_x, center_y), 5, (0, 255, 255), -1)
                height_text = f"离地高度: {ground_height:.2f}m"
                color_image = cv2AddChineseText(color_image, height_text, (x1, y1 - 30))
            else:
                warn_text = "测量无效（深度数据不足）"
                color_image = cv2AddChineseText(color_image, warn_text, (x1, y1 - 30), (255, 0, 0))

        cv2.imshow('Corn Height + SORT', color_image)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    pipeline.stop()
    cv2.destroyAllWindows()
