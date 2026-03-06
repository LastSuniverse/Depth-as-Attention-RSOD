import pandas as pd
from ultralytics import YOLO
import os
import torch

rgbd_yaml = "vedai_rgbd1024.yaml"
rgb_yaml = "vedai_rgb1024.yaml"

EVAL_IMGSZ = 1024

rgbd_models = [
    "v_rgbd_cma_n", "v_rgbd_cma_s",
    "v_rgbd_dual_n", "v_rgbd_dual_s",
    "v_rgbd_cbam_n", "v_rgbd_cbam_s",
    "v_rgbd_d_n", "v_rgbd_d_s",
    "v_rgbd_n", "v_rgbd_s",
]

rgb_models = [
    "v_rgb_n", "v_rgb_s",
    "v_5_n", "v_5_s",
    "v_11_n", "v_11_s",
]

def run_vedai_evaluation():
    table1_list = []
    table2_list = []
    
    tasks = [("RGB-D", rgbd_models), ("RGB", rgb_models)]
    
    for m_type, names in tasks:
        yaml_path = rgbd_yaml if m_type == "RGB-D" else rgb_yaml
        for name in names:
            path_1 = f"runs/detect/{name}/weights/best.pt"
            path_2 = f"runs/{name}/weights/best.pt"
            weights = path_1 if os.path.exists(path_1) else (path_2 if os.path.exists(path_2) else None)
            
            if not weights:
                print(f"Warning: Skipping {name}, not found")
                continue

            print(f"Analyzing VEDAI model: {name} ...")
            try:
                model = YOLO(weights)
                
                info_results = model.model.info(imgsz=EVAL_IMGSZ)
                
                params_m = round(info_results[1] / 1e6, 3)
                real_gflops = round(info_results[3], 2)
                
                metrics = model.val(data=yaml_path, imgsz=EVAL_IMGSZ, workers=0, verbose=False, save=False)
                
                to_pct = lambda x: f"{x * 100:.2f}"

                t1_row = {"Model": name, "all_mAP50": to_pct(metrics.box.map50)}
                for i, c_name in model.names.items():
                    clean_name = c_name.replace(" ", "_")
                    t1_row[f"{clean_name}_P"] = to_pct(metrics.box.p[i])
                table1_list.append(t1_row)

                table2_list.append({
                    "Model": name,
                    "Params(M)": f"{params_m:.3f}",
                    "GFLOPs": f"{real_gflops:.2f}",
                    "Precision": to_pct(metrics.box.mp),
                    "Recall": to_pct(metrics.box.mr),
                    "mAP50": to_pct(metrics.box.map50),
                    "mAP50-95": to_pct(metrics.box.map)
                })
                
                print(f"Completed analysis for {name}.")

            except Exception as e:
                print(f"Error with {name}: {e}")

    return pd.DataFrame(table1_list), pd.DataFrame(table2_list)

if __name__ == "__main__":
    df1, df2 = run_vedai_evaluation()
    
    if not df1.empty:
        df1.to_csv("VEDAI_Table1_Class_Precision.csv", index=False, encoding='utf-8-sig')
        df2.to_csv("VEDAI_Table2_Overall_Metrics.csv", index=False, encoding='utf-8-sig')

        print("\n" + "="*120)
        print(f" Table 1: VEDAI Class Precision (P) and Overall mAP50 (@{EVAL_IMGSZ}) ".center(120, "#"))
        print("-" * 120)
        print(df1.to_string(index=False))
        
        print("\n" + "="*120)
        print(f" Table 2: VEDAI Model Complexity and Overall Metrics (GFLOPs@{EVAL_IMGSZ}) ".center(120, "#"))
        print("-" * 120)
        print(df2.to_string(index=False))
        print("\n" + "="*120)
        print(f"Task completed! Results exported to CSV files.")
    else:
        print("Failed to get any data, please check weight paths or dataset configuration.")