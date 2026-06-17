import pandas as pd
import os

csv_files = [
    "D:/Microplastic/dinov3_filenames_mapping.csv",
    "D:/Microplastic/final_labeled_dataset.csv",
    "D:/Microplastic/fused_filenames_mapping.csv",
    "D:/Microplastic/physics_features.csv",
    "D:/Microplastic/physics_features_with_mci.csv",
    "D:/Microplastic/test_predictions.csv",
    "D:/Microplastic/WLL PHASE/dinov3_filenames_mapping.csv",
    "D:/Microplastic/WLL PHASE/fused_filenames_mapping.csv",
    "D:/Microplastic/WLL PHASE/physics_features.csv",
    "D:/Microplastic/WLL PHASE/well_predictions.csv"
]

with open("D:/Microplastic/csv_summary.txt", "w") as out:
    for f in csv_files:
        try:
            df = pd.read_csv(f)
            out.write(f"--- Dataset: {os.path.basename(f)} ---\n")
            out.write(f"Shape: {df.shape}\n")
            out.write(f"Columns: {list(df.columns)}\n")
            
            # Label distributions if there's a label column
            for col in ['label', 'Class', 'Prediction', 'Predicted_Class', 'True_Class']:
                if col in df.columns:
                    out.write(f"Label Distribution ({col}):\n{df[col].value_counts().to_dict()}\n")
            
            out.write(f"Missing Values: {df.isnull().sum().sum()}\n")
            out.write("="*50 + "\n\n")
        except Exception as e:
            out.write(f"Error reading {f}: {e}\n\n")
