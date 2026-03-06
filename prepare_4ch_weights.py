import torch
from ultralytics import YOLO

def create_4ch_with_yolo_class():
    print("Creating 4-channel model using YOLO class...")
    
    # Create model using YOLO class, specify input channels
    model = YOLO('ultralytics/cfg/models/v8/yolov8-rgbd.yaml')
    
    # Check the first convolutional layer
    first_conv = model.model.model[0].conv
    print(f"Current shape of the first convolutional layer: {first_conv.weight.shape}")
    
    # If input channels are already 4, save directly
    if first_conv.weight.shape[1] == 4:
        print("4-channel input detected, no modification needed, saving directly...")
    # If still 3 channels, modify manually
    elif first_conv.weight.shape[1] == 3:
        print("3-channel input detected, modifying to 4 channels...")
        
        # Get original weights
        original_weight = first_conv.weight.data
        out_channels, _, kh, kw = original_weight.shape
        
        # Create new 4-channel weights
        new_weight = torch.zeros(out_channels, 4, kh, kw)
        new_weight[:, :3, :, :] = original_weight
        torch.nn.init.normal_(new_weight[:, 3:, :, :], mean=0, std=0.01)
        
        # Create new convolutional layer
        new_conv = torch.nn.Conv2d(
            4, out_channels, 
            kernel_size=3, 
            stride=2, 
            padding=1, 
            bias=first_conv.bias is not None
        )
        new_conv.weight.data = new_weight
        
        if first_conv.bias is not None:
            new_conv.bias.data = first_conv.bias.data
        
        # Replace the convolutional layer in the model
        model.model.model[0].conv = new_conv
        
        print(f"Modified shape of the first convolutional layer: {model.model.model[0].conv.weight.shape}")
    else:
        print(f"Unknown number of input channels: {first_conv.weight.shape[1]}")
    
    # Save the model
    model.save('yolov8_4ch_directs.pt')
    print("Successfully saved 4-channel model: yolov8_4ch_directs.pt")
    return model

if __name__ == "__main__":
    create_4ch_with_yolo_class()