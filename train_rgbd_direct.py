from ultralytics import YOLO
import torch

def main():

    print("\n1. Loading model...")
    model = YOLO('yolov8_4ch_directn.pt')

    first_layer = model.model.model[0].conv
    print(f"Input channels of the first convolutional layer: {first_layer.weight.shape[1]}")
    assert first_layer.weight.shape[1] == 4, "Model is not 4-channel!"
    print("Model confirmed as 4-channel")

    try:
        results = model.train(
            data='C:/Users/suniverse/Desktop/yolov8-rgbd-detection-main/nwpu_vhr10_rgbd_yolo/nwpu_vhr10_rgbd_yolo.yaml',
            epochs=500,
            imgsz=1024,
            batch=8,
            device='cuda:0' if torch.cuda.is_available() else 'cpu',
            name='train_rgbd_python_n',
            project='runs/',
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
            workers=4,
            patience=100,
            cache=False,
            save=True,
            plots=True,
            verbose=True,
        )
        
        print(f"\nTraining device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
        
        print("\n" + "=" * 60)
        print("Training complete!")
        print("=" * 60)
        
        from pathlib import Path
        save_dir = Path(model.trainer.save_dir)
        best_pt = save_dir / 'weights' / 'best.pt'
        last_pt = save_dir / 'weights' / 'last.pt'
        
        print(f"Save directory: {save_dir}")
        print(f"Best model: {best_pt}")
        print(f"Last model: {last_pt}")
        
        model_to_check = best_pt if best_pt.exists() else last_pt
        
        if model_to_check.exists():
            best_model = torch.load(str(model_to_check), weights_only=False)
            channels = best_model['model'].model[0].conv.weight.shape[1]
            print(f"\nNumber of channels after training: {channels}")
            
            if channels == 4:
                print("Model remains 4-channel after training")
            else:
                print(f"Warning: Model has changed to {channels} channels after training")
        else:
            print(f"\nWarning: Model file {model_to_check} not found")
            
    except Exception as e:
        print(f"\nTraining failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()