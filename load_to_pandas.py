import glob
import os
import json
import pandas as pd


def load_ocr_text(text_files):

    all_content = []
    
    for file_path in text_files:
        with open(file_path, "r", encoding="utf-8") as f:
            text_file_content = f.read()
        
        all_content.append([os.path.basename(file_path).split('.')[0], text_file_content])
    
    print(len(all_content))
    return pd.DataFrame(
        all_content,
        columns=["file_name", "paddle_ocr_text"]
    )


def load_ocr_json(json_files):    

    all_content = []

    for file_path in json_files:
        with open(file_path, "r", encoding="utf-8") as f:
            json_file_content = json.load(f)

        all_content.append([os.path.basename(file_path).split('_')[0], json_file_content])

    print(len(all_content))
    return pd.DataFrame(
        all_content,
        columns=["file_name", "paddle_ocr_metadata"]
    )

