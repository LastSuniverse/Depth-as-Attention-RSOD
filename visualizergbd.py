import cv2
import numpy as np
import torch
import torch.nn.functional as F
import os
from ultralytics import YOLO
from ultralytics.nn.modules.conv import Concat
from ultralytics.data.augment import LetterBox

MODEL_PATH = r'C:\Users\suniverse\Desktop\yolov8-rgbd-detection-main\runs\v_rgbd_dual_s\weights\best.pt'
IMG_PATH   = r'C:\Users\suniverse\Desktop\yolov8-rgbd-detection-main\veida_yolo1024_4ch\images\train\00000334.png'
SAVE_DIR   = 'rgbd_00000334'
IMG_SIZE   = 1024

TARGET_LAYERS = {'P3': 34, 'P4': 37, 'P5': 40}

if not os.path.exists(SAVE_DIR): os.makedirs(SAVE_DIR)

model_obj = YOLO(MODEL_PATH)
model = model_obj.model
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
model.to(device)
model.eval()

def patch_concat_layers(model):
    def hook_fn(module, input):
        tensors = input[0]
        if isinstance(tensors, (list, tuple)) and len(tensors) > 1:
            target_size = tensors[0].shape[2:] 
            aligned_tensors = []
            for t in tensors:
                if t.shape[2:] != target_size:
                    t = F.interpolate(t, size=target_size, mode='nearest')
                aligned_tensors.append(t)
            return (aligned_tensors,)
        return input

    for m in model.modules():
        if isinstance(m, Concat):
            m.register_forward_pre_hook(hook_fn)

patch_concat_layers(model)

features = {}
def get_hook(name):
    def hook(m, i, o): features[name] = o.detach()
    return hook

for name, layer_id in TARGET_LAYERS.items():
    try:
        model.model[layer_id].register_forward_hook(get_hook(name))
    except Exception as e:
        print(f"Hook registration failed (Layer {layer_id}): {e}")

def preprocess_rgbd(img_path, target_size=1024):
    img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
    if img is None: raise ValueError("Image loading failed")
    
    lb = LetterBox(target_size, auto=False, stride=32)
    img_padded = lb(image=img)
    
    bgr = img_padded[:, :, :3]
    depth = img_padded[:, :, 3:]
    rgb = bgr[:, :, ::-1]
    
    rgbd = np.concatenate([rgb, depth], axis=2)
    tensor = rgbd.transpose((2, 0, 1))
    tensor = np.ascontiguousarray(tensor)
    tensor = torch.from_numpy(tensor).to(device).float()
    tensor /= 255.0
    
    return tensor.unsqueeze(0), rgb.astype(np.uint8)

input_tensor, base_rgb = preprocess_rgbd(IMG_PATH, IMG_SIZE)

with torch.no_grad():
    results = model_obj.predict(input_tensor, conf=0.25, imgsz=IMG_SIZE)[0]

def save_visualizations():
    res_plotted = results.plot()
    cv2.imwrite(os.path.join(SAVE_DIR, 'Detection_Result.jpg'), res_plotted)

    for name, feat in features.items():
        heatmap = torch.mean(feat, dim=1).squeeze()
        heatmap = F.relu(heatmap)
        
        max_val = torch.max(heatmap)
        if max_val > 0: heatmap /= max_val
        
        heatmap_np = heatmap.cpu().numpy()
        heatmap_resized = cv2.resize(heatmap_np, (IMG_SIZE, IMG_SIZE))
        heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
        
        bg_bgr = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2BGR)
        overlay = cv2.addWeighted(bg_bgr, 0.6, heatmap_color, 0.4, 0)
        
        save_path = os.path.join(SAVE_DIR, f'Heatmap_{name}.jpg')
        cv2.imwrite(save_path, overlay)
        print(f"Successfully saved heatmap: {save_path}")

save_visualizations()
print(f"\nProcessing complete! Results saved in {SAVE_DIR}.")