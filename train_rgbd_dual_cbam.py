from ultralytics import YOLO
import torch
import sys

def main():

    weights_path = 'C:/Users/suniverse/Desktop/yolov8-rgbd-detection-main/yolov8s_rgbd_dual_cbam.pt' 
    data_yaml = 'C:/Users/suniverse/Desktop/yolov8-rgbd-detection-main/nwpu_vhr10_rgbd_yolo/nwpu_vhr10_rgbd_yolo.yaml'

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
            epochs=500,
            imgsz=1024,
            batch=batch_size,
            optimizer='AdamW',
            lr0=0.001,
            lrf=0.01,
            weight_decay=0.05,
            warmup_epochs=3.0,
            device='0',
            workers=4,
            project='runs/s_rgbd_cbam_v_s3',
            name='train_s_cbam_geometric_aug_v1024',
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
        print("\nInsufficient video memory (OOM)!")
        print(f"Current batch={batch_size} is too large.")
        print("Please modify batch_size = 8 or 4 in the script and rerun.")
    except Exception as e:
        print(f"\nAn error occurred during training: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()