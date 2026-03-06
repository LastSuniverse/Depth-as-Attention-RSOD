from ultralytics import YOLO
import torch
import sys

def main():

    data_yaml_path = 'C:/Users/suniverse/Desktop/yolov8-rgbd-detection-main/vedai_rgbd1024.yaml'
    model_weight_path = 'yolo11s_rgbd_dual_pretrain.pt' 

    print(f"\n1. Loading model: {model_weight_path} ...")
    try:
        model = YOLO(model_weight_path)
    except Exception as e:
        print(f"Failed to load model: {e}")
        print("Tip: Please check if you have correctly modified ultralytics/nn/tasks.py and common.py to support the Slice module")
        return

    print("\n2. Starting training...")
    
    device_info = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
    print(f"   Device: {torch.cuda.get_device_name(0) if device_info else 'CPU'}")
    
    batch_size = 4 
    try:
        results = model.train(
            data=data_yaml_path,
            epochs=500,
            imgsz=1024,
            batch=batch_size,
            device='0',
            workers=4,
            project='runs/v_11rgbd_dual_s',
            name='train_n_dual_geometric_aug',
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
            patience=100,
            cache=False,
            save=True,
            plots=True,
            verbose=True,
        )
        
        print("\n" + "=" * 60)
        print("Training complete!")
        print(f"Results saved in: {model.trainer.save_dir}")
        print("=" * 60)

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