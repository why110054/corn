from ultralytics import YOLO
import cv2
import numpy as np
import pyrealsense2 as rs
from PIL import Image, ImageDraw, ImageFont
from sort import Sort
import os  # 用于创建文件夹

# ------------------最终版实时检测带截图的，按S截图 --------------------
# ------------------- 初始化YOLO模型 -------------------
model = YOLO(r'D:\\ultralytics-yolo11-main\\best.pt')

# ------------------- 初始化SORT跟踪器 -------------------
tracker = Sort(max_age=5, min_hits=3, iou_threshold=0.3)

# ------------------- 配置RealSense相机 -------------------
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
profile = pipeline.start(config)

depth_sensor = profile.get_device().first_depth_sensor()
depth_scale = depth_sensor.get_depth_scale()
align_to = rs.stream.color
align = rs.align(align_to)

# ------------------- 加载中文字体 -------------------
try:
    font = ImageFont.truetype("simhei.ttf", 20)
except:
    font = ImageFont.load_default()

CAMERA_HEIGHT = 0.75  # 相机安装高度（米）

# -------------- 保存开关 & 保存路径 --------------
SAVE_RESULTS = True  # True开启保存，False关闭保存
SAVE_DIR = './results'
if SAVE_RESULTS:
    os.makedirs(SAVE_DIR, exist_ok=True)

def cv2AddChineseText(img, text, position, textColor=(255, 255, 255), textSize=20):
    """在OpenCV图像上添加中文文本"""
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    draw.text(position, text, font=font, fill=textColor)
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

def get_cloud_centroid_height(depth_frame, box, camera_height):
    point_cloud = []
    depth_intrin = depth_frame.profile.as_video_stream_profile().intrinsics
    h, w = depth_frame.get_height(), depth_frame.get_width()

    x_start = max(0, min(w-1, box[0] + 5))
    x_end   = max(0, min(w-1, box[2] - 5))
    y_start = max(0, min(h-1, box[1] + 5))
    y_end   = max(0, min(h-1, box[3] - 5))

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

        color_image = np.asanyarray(color_frame.get_data())
        results = model(color_image)

        for result in results:
            boxes = result.boxes
            detections = []
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                score = box.conf[0].cpu().numpy() if hasattr(box.conf[0], 'cpu') else box.conf[0]
                detections.append([x1, y1, x2, y2, score])

            detections = np.array(detections)
            if detections.shape[0] == 0:
                tracked_objects = np.empty((0, 5))
            else:
                tracked_objects = tracker.update(detections)

            for obj in tracked_objects:
                x1, y1, x2, y2, obj_id = map(int, obj)
                ground_height = get_cloud_centroid_height(depth_frame, [x1, y1, x2, y2], CAMERA_HEIGHT)

                # 绘制边界框和ID
                cv2.rectangle(color_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                id_text = f'ID: {obj_id}'
                color_image = cv2AddChineseText(color_image, id_text, (x1, y1 - 60), (0, 255, 0))

                if ground_height is not None:
                    center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
                    cv2.circle(color_image, (center_x, center_y), 5, (0, 255, 255), -1)
                    height_text = f"离地高度: {ground_height:.2f}m"
                    color_image = cv2AddChineseText(color_image, height_text, (x1, y1 - 30))
                else:
                    warn_text = "测量无效（深度数据不足）"
                    color_image = cv2AddChineseText(color_image, warn_text, (x1, y1 - 30), (255, 0, 0))

        # 显示检测结果
        cv2.imshow('Corn Height + SORT', color_image)

        # 按下 's' 键保存当前帧截图
        if cv2.waitKey(1) & 0xFF == ord('s'):
            screenshot_path = os.path.join(SAVE_DIR, f'screenshot_{frame_count:06d}.jpg')
            cv2.imwrite(screenshot_path, color_image)
            print(f"截图已保存：{screenshot_path}")

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    pipeline.stop()
    cv2.destroyAllWindows()
