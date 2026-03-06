import cv2
import numpy as np
import torch
import torch.nn.functional as F
import os
import yaml
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

MODEL_PATH = r'C:\Users\suniverse\Desktop\yolov8-rgbd-detection-main\runs\v_rgb_n\weights\best.pt'
IMG_PATH   = r'C:\Users\suniverse\Desktop\yolov8-rgbd-detection-main\veida_rgbd_dataset_clean\train\rgb\00000334.jpg'
LABEL_PATH = r'C:\Users\suniverse\Desktop\yolov8-rgbd-detection-main\veida_rgbd_dataset_clean\train\labels\00000334.txt'
YAML_PATH  = r'C:\Users\suniverse\Desktop\yolov8-rgbd-detection-main\vedai_rgb1024.yaml'

SAVE_DIR = 'rgb00000334_output'
IMG_SIZE = 1024

TARGET_LAYERS = {'P3': 15, 'P4': 18, 'P5': 21}

if not os.path.exists(SAVE_DIR): os.makedirs(SAVE_DIR)

class_names = {}
try:
    with open(YAML_PATH, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)
        class_names = data.get('names', {})
except Exception as e:
    print(f"Failed to read YAML: {e}")

def get_class_name(cls_id):
    if isinstance(class_names, dict):
        return class_names.get(cls_id, f"ID_{cls_id}")
    return class_names[cls_id] if cls_id < len(class_names) else f"ID_{cls_id}"

model_obj = YOLO(MODEL_PATH)
model = model_obj.model
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
model.to(device)
model.eval()

features = {}
def get_hook(name):
    def hook(m, i, o): features[name] = o.detach()
    return hook

for name, layer_id in TARGET_LAYERS.items():
    model.model[layer_id].register_forward_hook(get_hook(name))

img_bgr = cv2.imread(IMG_PATH)
if img_bgr is None: raise FileNotFoundError(f"Image not found: {IMG_PATH}")

lb = LetterBox(IMG_SIZE, auto=False, stride=32)
img_padded = lb(image=img_bgr)

img_rgb = img_padded[:, :, ::-1].copy() 

input_tensor = torch.from_numpy(img_rgb.transpose(2, 0, 1)).float().unsqueeze(0).to(device) / 255.0

with torch.no_grad():
    results = model_obj.predict(input_tensor, conf=0.25, imgsz=IMG_SIZE)[0]

img_predict = results.plot() 
cv2.imwrite(os.path.join(SAVE_DIR, 'Result_Prediction.jpg'), img_predict)

img_gt = img_padded.copy()
h_orig, w_orig = img_bgr.shape[:2]

if os.path.exists(LABEL_PATH):
    r = min(IMG_SIZE / h_orig, IMG_SIZE / w_orig)
    nw, nh = int(round(w_orig * r)), int(round(h_orig * r))
    dw, dh = (IMG_SIZE - nw) / 2, (IMG_SIZE - nh) / 2
    
    with open(LABEL_PATH, 'r') as f:
        for line in f.readlines():
            parts = line.strip().split()
            if len(parts) < 5: continue
            cls_id = int(float(parts[0]))
            x_c, y_c, bw, bh = map(float, parts[1:5])
            
            real_x1 = (x_c - bw/2) * nw + dw
            real_y1 = (y_c - bh/2) * nh + dh
            real_x2 = (x_c + bw/2) * nw + dw
            real_y2 = (y_c + bh/2) * nh + dh
            
            cv2.rectangle(img_gt, (int(real_x1), int(real_y1)), (int(real_x2), int(real_y2)), (0, 255, 0), 2)
            cv2.putText(img_gt, get_class_name(cls_id), (int(real_x1), int(real_y1) - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

cv2.imwrite(os.path.join(SAVE_DIR, 'Result_GroundTruth.jpg'), img_gt)

def save_heatmap(feat, base_img, name):
    heatmap = torch.mean(feat, dim=1).squeeze()
    heatmap = F.relu(heatmap)
    
    if torch.max(heatmap) > 0:
        heatmap /= torch.max(heatmap)
    heatmap = heatmap.cpu().numpy()
    
    heatmap = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
    heatmap = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    
    overlay = cv2.addWeighted(base_img, 0.6, heatmap_color, 0.4, 0)
    cv2.imwrite(os.path.join(SAVE_DIR, f'Heatmap_{name}.jpg'), overlay)

for name in TARGET_LAYERS.keys():
    if name in features:
        save_heatmap(features[name], img_padded, name)

print(f"\nSuccess! Results saved to: {SAVE_DIR}")