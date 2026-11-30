import base64
import cv2
import glob
import json
import os
import pandas as pd
import pytesseract

from dotenv import load_dotenv
from image_preprocess.image_preprocess_wrapper import ImagePreprocessorWrapper
from load_to_pandas import load_ocr_json, load_ocr_text
from openai import OpenAI
from OCR.paddleocr import OCRModel
from OCR.tesseractocr import TesseractModel
from pathlib import Path

def create_client():
    # Load environment variables from .env
    load_dotenv()

    # Read API key
    api_key = os.getenv("OPENAI_API_KEY")

    # Initialize the client with your API key
    if not api_key:
        raise ValueError("OPENAI_API_KEY not found in environment variables")

    # Initialize OpenAI client
    client = OpenAI(api_key=api_key)

    return client

def load_prompt():
    with open("LLM_Prompts.txt") as f:
        prompt = f.read()
        f.close()

    return prompt

def openAI_llm_generate(client, chosen_model, prompt, base64_image, params):
    """
    Sends a receipt image and extraction prompt to OpenAI.
    
    :param prompt: Chosen Prompt
    :param text: The Journal Entry
    """ 
    completion = client.chat.completions.create(
        model = chosen_model,
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": [
                    {
                        "type": "text",
                        "text": "Extract all receipt information from this image."
                    },
                    { 
                        "type": "image_url", 
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64_image}",
                            "detail": "high"
                        }
                    }
                ]
            }
        ],
        response_format={"type": "json_object"},
        **params
    )


    return {
        "content": completion.choices[0].message.content,
        "finish_reason": completion.choices[0].finish_reason,
        "usage": completion.usage.model_dump() if completion.usage else None,
        "model": completion.model,
        "id": completion.id
    }

def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")

def generate_ground_truth():
    ocr_data_df = pd.read_csv("ocr_dataset.csv")
    files_names = ocr_data_df['file_name'].to_list()
    client = create_client()
    results = []
    prompt = load_prompt()

    params = {
        "max_completion_tokens": 4096,
        "reasoning_effort": "medium"
    }

    for file in files_names:
        image_path = Path(f"datasets/SROIE2019/train/img/{file}.jpg")
        try:
            base64_image = encode_image(image_path)
            response = openAI_llm_generate(client, "gpt-6.1-sol", prompt, base64_image, params)
            # Parse JSON response
            receipt_data = json.loads(response["content"])
            results.append([file, json.dumps(receipt_data, ensure_ascii=False)])
        except  Exception as e:
            print(f"Error processing {file}: {e}")
            results.append([file, None])

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        'generated_ground_truth.csv',
        columns=[''],
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\nProcessing complete.")
    print(f"Total receipts: {len(files_names)}")
    print(f"Successfully processed: {results_df['receipt_json'].notna().sum()}")
    print(f"Failed: {results_df['receipt_json'].isna().sum()}")
    print("Output saved to: generated_ground_truth.csv")

# eg: zenodo 200 with labels (200)/1008-receipt.jpg"
def run_tesseract(dataset="SROIE"):
    if dataset == "SROIE":
        base_path_SROIE = "datasets/SROIE2019/"
        image_folder = os.path.join(base_path_SROIE, "train/img")
    elif dataset == "CORD":
        base_path_CORD = "datasets/CORD_300/CORD"
        image_folder = os.path.join(base_path_CORD, "train/image")
    elif dataset == "CORD_extra":
            base_path_CORD = "datasets/CORD_300/CORD"
            image_folder = os.path.join(base_path_CORD, "extra")
    elif dataset == "kaggle":
        image_folder = "datasets/kaggle_receipts"
    else:
        base_path_Zenodo = "datasets/zenodo_200"
        image_folder = os.path.join(base_path_Zenodo, "Images")

    image_files = sorted(
        glob.glob(os.path.join(image_folder, "*.jpg")) +
        glob.glob(os.path.join(image_folder, "*.JPG")) +
        glob.glob(os.path.join(image_folder, "*.png")) +
        glob.glob(os.path.join(image_folder, "*.PNG"))
    )
    image_preprocess_wrapper = ImagePreprocessorWrapper()
    ocr = TesseractModel()
    del image_files[:300]
    for image_path in image_files:
        print(f"Processing: {image_path}")
        image = cv2.imread(image_path)
        if image is None:
            print(f"Could not load: {image_path}")
            continue
        # Preprocess image
        cropped_image = image_preprocess_wrapper.preprocess_image(image)
        if cropped_image is None:
            print(f"Preprocessing failed: {image_path.name}")
            continue
        ocr.process_ocr(image_path, image_path)
        print(f"Completed: {image_path}")

if __name__ == "__main__":
    #run_tesseract()
    # Folder containing receipt images
    # image_folder = Path("/Users/sijanbhattarai/Receipt Error Detection/datasets/zenodo_200")
    image_folder = Path("datasets/SROIE2019/train/img")
    image_preprocess_wrapper = ImagePreprocessorWrapper()
    ocr = OCRModel()
    count = 0
    for image_path in sorted(image_folder.glob("*.jpg")):
        if count > 299:
            print(f"Processing: {image_path.name}")
            image = cv2.imread(str(image_path))
            if image is None:
                print(f"Could not load: {image_path}")
                continue
            
            # Preprocess image
            cropped_image = image_preprocess_wrapper.preprocess_image(image)
            if cropped_image is None:
                print(f"Preprocessing failed: {image_path.name}")
                continue
            
            ocr.process_ocr(cropped_image, image_path)
            print(f"Completed: {image_path.name}")
        else:
            count = count + 1
            print(count)
    
    text_files = sorted(
            glob.glob(os.path.join("datasets/SROIE2019/train/img/text_files", "*.txt"))
    )

    json_files = sorted(
            glob.glob(os.path.join("datasets/SROIE2019/train/img/json_files", "*.json"))
    )

    if not Path('ocr_dataset.csv').is_file() or len(pd.read_csv('ocr_dataset.csv')) != len(text_files):
        text_df = load_ocr_text(text_files)
        json_df = load_ocr_json(json_files)
        ocr_data_df = pd.merge(text_df, json_df, on='file_name', how='inner')
        ocr_data_df.to_csv("ocr_dataset.csv")
    else:
        ("Already created OCR text and metadata file")

    if not Path('generated_ground_truth.csv').is_file():
        generate_ground_truth()
    else:
        ("Already extracted ground truth using chatgpt")

    ground_truth_df = pd.read_csv("generated_ground_truth.csv")
    ocr_output_df = pd.read_csv("ocr_dataset.csv")
    subset_df  = pd.merge(ground_truth_df, ocr_output_df, on='file_name', how='inner')
    subset_df.to_csv("receipt_dataset_subset.csv")

