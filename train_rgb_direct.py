from ultralytics import YOLO
import torch
import sys
import os

def main():
    weights_path = 'yolov8n_hierarchical_init.pt' 
    data_yaml = 'C:/Users/suniverse/Desktop/yolov8-rgbd-detection-main/vedai_rgbd1024.yaml'
    
    if not os.path.exists(weights_path):
        print(f"Error: Initial weights {weights_path} not found. Please run the weight migration script first.")
        return

    print(f"Loading model: {weights_path} ...")
    try:
        model = YOLO(weights_path)
    except Exception as e:
        print(f"Failed to load model: {e}")
        return

    batch_size = 8   
    
    try:
        model.train(
            data=data_yaml,
            epochs=800,
            imgsz=1024,
            batch=batch_size,
            device='0',
            optimizer='AdamW',
            lr0=0.001,
            lrf=0.01,
            weight_decay=0.05,
            warmup_epochs=3.0,
            workers=4,
            project='runs/nvedai_rgbd_d_1024_cma',
            name='sobel_nwpu_dfpn_geo_memory_v1024_aug', 
            exist_ok=True,
            mosaic=1.0,
            scale=0.5,
            fliplr=0.5,
            degrees=45.0,
            translate=0.1,
            hsv_h=0.0,         
            hsv_s=0.0,         
            hsv_v=0.0,         
            mixup=0.0,         
            copy_paste=0.0,    
            amp=False,
            deterministic=False,
            patience=200,
            cache=False,       
            save=True,
            plots=True,
            verbose=True,
        )
        
    except torch.cuda.OutOfMemoryError:
        print("\nInsufficient video memory! Please reduce batch_size to 4.")
    except Exception as e:
        print(f"\nTraining error: {e}")

if __name__ == '__main__':
    main()