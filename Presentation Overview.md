Because the presentation constraints at the top of your prompt were left with their default placeholders, I have designed this deck for the standard **12-minute Milestone / Progress Presentation (13 Slides)** suitable for **Google Slides, PowerPoint, or LaTeX Beamer**. 

To save your team time, I have provided **both** the high-level **Slide Outline & Team Speaking Division** and the **Complete Slide-by-Slide Content, Visual Blueprints, and Word-for-Word Speaker Notes** below.

---

# Part 1: Presentation Blueprint & 3-Way Team Division

To keep the presentation engaging and evenly distributed, the 13 slides are divided into three logical acts (~4 minutes per speaker):

| Speaker | Role / Narrative Arc | Slides | Est. Time |
| :--- | :--- | :--- | :--- |
| **1. Sijan Bhattarai** | **The "Why" & System Overview:** Problem motivation, why OCR/commercial LLMs fall short, literature gap, and high-level 5-stage architecture. | Slides 1 – 4 | ~3.5 mins |
| **2. Manny Adeniji** | **The "How" (Pipeline & Data):** Deep dive into OpenCV preprocessing, OCR engines, QLoRA SLM structuring, arithmetic error-correction loop, and dataset curation. | Slides 5 – 8 | ~4.0 mins |
| **3. Joshua Garcia** | **The "Results" (Baselines, Evaluation & Roadmap):** Zero-shot SLM benchmarks, syntax vs. accuracy insights, RapidFuzz evaluation methodology, and next steps. | Slides 9 – 13 | ~4.5 mins |

---

# Part 2: Slide-by-Slide Deck, Visuals & Speaker Notes

---

## SLIDE 1: Title Slide
**Speaker:** Sijan Bhattarai (0:00 – 0:30)

### Slide Content:
* **Title:** Fine-Tuned LLM-Based Receipt Information Extraction with Consistency-Guided Error Correction
* **Subtitle:** Automating Financial Document Structuring Using Small Language Models (<5B)
* **Authors:** Sijan Bhattarai, Manny Adeniji, Joshua Garcia
* **Affiliation:** Department of Computer Science, Kansas State University

### Visual / Layout Suggestion:
* Clean title layout with Kansas State University colors (purple/white/grey accents).
* **Right-side Graphic:** A sleek conceptual graphic showing a crumpled/skewed physical receipt photo transforming into a clean, validated JSON code block with a green checkmark.

### Speaker Notes (Sijan):
> "Hello everyone. Today, Manny, Joshua, and I are excited to present our Deep Learning project: *Fine-Tuned LLM-Based Receipt Information Extraction with Consistency-Guided Error Correction*. Our goal is to build an accurate, privacy-preserving, and lightweight pipeline that converts messy, real-world receipt photos into verified, structured financial data."

---

## SLIDE 2: Problem Statement & Motivation
**Speaker:** Sijan Bhattarai (0:30 – 1:30)

### Slide Content:
* **Real-World Goal:** Automate personal expense tracking by transforming raw receipt images into structured JSON records.
* **Why Traditional OCR Alone Fails:**
  * Receipts suffer from varied store layouts, thermal ink fading, wrinkles, and skewed camera angles.
  * Raw OCR outputs unstructured text strings and frequent character recognition errors.
* **The LLM Dilemma (Commercial APIs vs. Small Language Models):**
  * **Large Commercial LLMs:** High accuracy, but costly at scale, high latency, and expose sensitive personal financial data to third-party servers.
  * **Small Open-Weight Models (<5B Parameters):** Can run locally on low-cost hardware, *but* out-of-the-box they break JSON syntax, hallucinate or omit keys, and make numerical extraction errors.

### Visual / Layout Suggestion:
* **3-Column Comparison Graphic:**
  1. *Raw OCR:* Shows a skewed receipt $\rightarrow$ messy, unaligned raw text dump (Red 'X').
  2. *Cloud Commercial LLM:* Shows receipt $\rightarrow$ Cloud icon with `$$$` and Privacy Lock broken (Yellow Warning).
  3. *Our Approach (Fine-Tuned SLM + Verification):* Local server icon (<5B params) $\rightarrow$ Verified JSON (Green Check).

### Speaker Notes (Sijan):
> "Why is receipt extraction still a hard problem? For personal expense tracking, users just want to snap a photo of a receipt and get structured spending categories and totals. However, traditional OCR engines alone aren't enough—receipts have wildly different layouts, faded thermal ink, and skewed angles, meaning OCR just gives us noisy, unstructured text.
> 
> While massive commercial LLMs like GPT-4 can parse this text, they are expensive at scale, introduce latency, and raise privacy concerns when handling personal financial records. On the other hand, Small Language Models—under 5 billion parameters—can be hosted cheaply and privately. The catch? Out of the box, small models struggle to maintain strict JSON syntax, drop required keys, and frequently misread prices. Our project bridges this gap."

---

## SLIDE 3: Related Work & Our Research Gap
**Speaker:** Sijan Bhattarai (1:30 – 2:30)

### Slide Content:
* **Benchmark Datasets:** 
  * *SROIE* (Huang et al., 2019) and *CORD* (Park et al., 2019) established foundational receipt extraction benchmarks.
* **Multimodal Document AI:**
  * *LayoutLMv3* (Huang et al., 2022), *Donut* (Kim et al., 2022), and *DocLLM* (Wang et al., 2024) integrate spatial layout and visual features.
* **Parameter-Efficient Fine-Tuning (PEFT):**
  * *LoRA* (Hu et al., 2022) and *QLoRA* (Dettmers et al., 2023) enable adapting LLMs in 4-bit precision on consumer GPUs.
* **Hybrid Verification (Our Inspiration):**
  * *Mifsud et al. (2025)* combined LayoutLMv3 with rule-based post-processing, boosting F1 from **95.3% $\rightarrow$ 98.0%**.
  * **Our Contribution:** We extend consistency-guided verification to **generative SLMs (<5B)**, using **arithmetic domain rules** and **spatial bounding-box localization** to iteratively re-extract uncertain regions.

### Visual / Layout Suggestion:
* **2x2 Quadrant or Evolution Timeline:**
  * *Box 1:* Datasets (SROIE, CORD)
  * *Box 2:* Document Backbones (LayoutLMv3, Donut, DocLLM)
  * *Box 3:* Efficient Adaptation (LoRA, QLoRA)
  * *Box 4 (Highlighted):* Hybrid Rule-Guided Correction (Mifsud et al., 2025 $\rightarrow$ **Our Generative SLM + Spatial Re-Extraction Pipeline**).

### Speaker Notes (Sijan):
> "Our work builds on four pillars of recent literature. First, datasets like CORD and SROIE standardized receipt parsing. Second, models like LayoutLMv3, Donut, and DocLLM showed the importance of spatial and layout cues. Third, LoRA and QLoRA made it possible to fine-tune language models on a single GPU using 4-bit quantization.
> 
> Most importantly, we draw inspiration from Mifsud et al. in 2025, who showed that pairing LayoutLMv3 with rule-based correction boosted F1 scores from 95.3% to 98%. We extend this hybrid philosophy to generative Small Language Models: instead of blindly trusting the SLM's first pass, we enforce mathematical accounting rules on the output and trace errors back to the physical image."

---

## SLIDE 4: Proposed 5-Stage System Architecture
**Speaker:** Sijan Bhattarai (2:30 – 3:30)

### Slide Content:
1. **Stage 1: Image Preprocessing (OpenCV):** Denoising, binarization, contour cropping, and deskewing.
2. **Stage 2: Dual OCR Extraction Layer:** Extracts text, 2D bounding boxes, and confidence scores via **PaddleOCR** / **Tesseract**.
3. **Stage 3: SLM JSON Structuring (QLoRA):** Fine-tuned <5B model maps noisy OCR text into a strict financial JSON schema.
4. **Stage 4: Arithmetic Consistency Validation:** Programmatic verification of line-item sums and receipt totals.
5. **Stage 5: Targeted Error Localization & Re-Extraction:** Traces arithmetic failures to low-confidence numeric bounding boxes for localized re-OCR.

### Visual / Layout Suggestion:
* **Full-Width System Flowchart (Horizontal Pipeline with Feedback Loop):**
  ```
  [Raw Image] 
      ──► (1. OpenCV Crop/Deskew) 
      ──► (2. OCR: Text + BBoxes + Conf) 
      ──► (3. QLoRA SLM <5B) 
      ──► (4. Arithmetic Verifier) ──► [Valid JSON Output]
                  │ (If Math Fails)
                  ▼
      (5. Localize Low-Conf Numeric BBoxes & Crop) ──► Loops back to Stage 2/3
  ```

### Speaker Notes (Sijan):
> "Here is the bird's-eye view of our five-stage architecture. First, a raw receipt image goes through an OpenCV preprocessing pipeline to isolate and deskew the document. Second, our OCR layer extracts not just raw text, but also 2D spatial bounding boxes and token confidence scores. Third, a QLoRA-adapted Small Language Model structures that noisy text into a standardized JSON schema.
> 
> Stages 4 and 5 are where our system becomes self-correcting: an arithmetic verifier checks whether the extracted item prices actually add up to the subtotal and total. If the math fails, Stage 5 avoids reprocessing the whole image—instead, it uses the OCR confidence scores and bounding boxes to crop only the suspicious numbers and re-extracts them. Now, I'll hand it over to Manny to walk through the technical details of each stage."

---

## SLIDE 5: Stages 1 & 2 — Image Preprocessing & OCR Layer
**Speaker:** Manny Adeniji (3:30 – 4:30)

### Slide Content:
* **Stage 1: OpenCV 6-Step Preprocessing Pipeline**
  $$\text{Grayscale} \rightarrow \text{Gaussian Blur} \rightarrow \text{Otsu Binarization} \rightarrow \text{Morphological Closing} \rightarrow \text{Largest Area Contour} \rightarrow \text{Crop \& Deskew}$$
  * *Current Limitation:* Performs strongly on dark/contrasting backgrounds, but struggles when receipts rest on white surfaces or extend past camera edges.
* **Stage 2: OCR Extraction Layer (PaddleOCR vs. Tesseract)**
  * Evaluates two open-source OCR engines side-by-side.
  * Retains three critical outputs per token: **Raw Text**, **2D Bounding Box Coordinates**, and **Confidence Score**.

### Visual / Layout Suggestion:
* **Top Half:** Step-by-step image strip showing one receipt transforming through the 6 OpenCV stages (Raw $\rightarrow$ Blurred $\rightarrow$ Otsu Binary $\rightarrow$ Closed $\rightarrow$ Green Contour Box $\rightarrow$ Deskewed Crop).
* **Bottom Left:** Small "Failure Case" inset image showing a white receipt on a white table where contour detection bleeds into the background.
* **Bottom Right:** Snippet of OCR output showing `["17,500", bbox: [x1,y1,x2,y2], conf: 0.64]`.

### Speaker Notes (Manny):
> "Thank you, Sijan. Let's look closer at Stages 1 and 2. To give our OCR engines the cleanest possible input, we built a six-step OpenCV pipeline. We convert the image to grayscale, apply Gaussian blur to reduce noise, and use Otsu's binarization. Next, morphological closing fills gaps in broken thermal text, allowing us to sort contours by area, isolate the largest rectangular contour as the receipt, and deskew it. While this works great on dark backgrounds, we noticed a limitation during testing: when a white receipt sits on a white background or gets cut off by the camera frame, contour detection can fail—something we are actively addressing.
> 
> In Stage 2, we feed the processed image into either PaddleOCR or Tesseract. Crucially, we don't just grab the raw string; we preserve the 2D spatial bounding boxes and token-level confidence scores, which are essential for our downstream error-correction loop."

---

## SLIDE 6: Stage 3 — SLM JSON Structuring via QLoRA
**Speaker:** Manny Adeniji (4:30 – 5:30)

### Slide Content:
* **Parameter-Efficient Fine-Tuning Setup:**
  * **Quantization:** 4-bit NormalFloat (NF4) + Double Quantization via `bitsandbytes`.
  * **Adapters:** Low-Rank Adapters (QLoRA) with `BF16` / `FP16` mixed-precision compute.
  * **Deterministic Decoding:** `do_sample = False`, `max_new_tokens = 512` to enforce reproducible syntax.
* **Normalized Target JSON Schema:**
  * **Document-Level Fields (8):** `store_name`, `date`, `subtotal`, `tax`, `total`, `discount`, `tip`, `service_charge`
  * **Line-Item Array (`items`):** `item_name`, `quantity`, `unit_price`, `total_price`, `category`

### Visual / Layout Suggestion:
* **Left Side:** Diagram of Frozen 4-bit NF4 Base SLM (<5B) with lightweight trainable LoRA Adapter matrices ($A \times B$) attached.
* **Right Side:** Clean, syntax-highlighted JSON box displaying the exact target schema keys so the audience can immediately visualize the expected model output.

### Speaker Notes (Manny):
> "In Stage 3, we pass the OCR text into an instruction-tuned Small Language Model under 5 billion parameters. To fine-tune these models efficiently on limited GPU memory, we use QLoRA with 4-bit NormalFloat quantization, double quantization, and BF16 or FP16 compute precision. During inference, we disable sampling—setting `do_sample` to False with a 512-token cap—to keep outputs deterministic and syntactically strict.
> 
> On the right, you can see our unified target schema. Every receipt, regardless of its original layout, is mapped into eight top-level financial fields—like subtotal, tax, tip, discount, and total—alongside an array of line items containing the item name, quantity, unit price, total price, and spending category."

---

## SLIDE 7: Stages 4 & 5 — Consistency Verification & Targeted Re-Extraction
**Speaker:** Manny Adeniji (5:30 – 6:30)

### Slide Content:
* **Stage 4: Rule-Based Arithmetic Consistency Checks**
  * **Rule 1 (Line-Item Consistency):** 
    $$\sum_{i=1}^{n} \text{item\_total\_price}_i \approx \text{subtotal}$$
  * **Rule 2 (Grand Total Consistency):** 
    $$\text{subtotal} + \text{tax} + \text{tip} + \text{service\_charge} - \text{discount} \approx \text{total}$$
* **Stage 5: Targeted Error Localization & Iterative Re-Extraction**
  * When Rule 1 or Rule 2 fails, we avoid costly full-image reprocessing.
  * The verifier flags numeric tokens with **low OCR confidence scores**, uses their **2D bounding boxes** to crop those exact sub-regions from the original image, and re-runs OCR + extraction up to a max retry threshold.

### Visual / Layout Suggestion:
* **Visual Example of a Math Mismatch:**
  * Show a sample receipt where Item 1 (`$10.00`) + Item 2 (`$5.00` misread by OCR as `$8.00` with confidence `0.51`) $\neq$ Subtotal (`$15.00`).
  * Show an arrow pointing from the failed Rule 1 check directly to the bounding box around `$8.00` on the receipt image, zooming in on it for re-extraction.

### Speaker Notes (Manny):
> "Even after fine-tuning, an SLM cannot fix a number that the OCR engine misread due to a crease or smudge. That brings us to Stages 4 and 5. In Stage 4, we apply two domain-specific accounting rules: first, the sum of all extracted line-item total prices must equal the receipt's subtotal; second, the subtotal plus tax, tip, and service charges minus any discounts must equal the grand total.
> 
> If either equation fails, Stage 5 kicks in. Rather than re-running the entire receipt, our pipeline traces the discrepancy back to the numeric tokens from Stage 2 that had the lowest OCR confidence scores. We use their 2D bounding boxes to crop just those tiny suspicious regions at higher resolution, re-extract the numbers, and update the JSON iteratively up to a maximum attempt threshold."

---

## SLIDE 8: Dataset Construction & Experimental Setup
**Speaker:** Manny Adeniji (6:30 – 7:30)

### Slide Content:
* **Multi-Source Dataset Unification (~800 Total Receipts):**
  * **Zenodo Restaurant Receipt Dataset:** Provides raw receipt images with text-level financial labels.
  * **CORD (Consolidated Receipt Dataset):** Provides rich spatial and semantic annotations.
  * *(Planned Expansion: ICDAR 2019 SROIE dataset).*
* **Ground-Truth Normalization:**
  * Harmonized heterogeneous source annotations into our single canonical JSON format.
* **Reproducible Data Split (`seed = 42`):**
  * **Training Set:** 80% (~640 receipts)
  * **Validation Set:** 10% (~80 receipts)
  * **Test Set:** 10% (**79 held-out test receipts** used for all baseline benchmarks)

### Visual / Layout Suggestion:
* **Data Pipeline Funnel Graphic:**
  * Two cylinders at the top (**Zenodo Dataset** + **CORD Dataset**) $\rightarrow$ flowing into a **"Schema Normalization Engine"** $\rightarrow$ producing **~800 Unified JSON Ground-Truth Samples** $\rightarrow$ split into a horizontal bar chart showing **80% Train | 10% Val | 10% Test (n=79)**.

### Speaker Notes (Manny):
> "To train and evaluate our system, we combined receipt images from two distinct sources: the Zenodo restaurant receipt dataset, which contains raw text labels, and the CORD dataset, which features detailed spatial and semantic annotations—with plans to add SROIE next. 
> 
> Because Zenodo and CORD use completely different annotation structures, a major engineering milestone was writing a normalization pipeline to convert both into our unified JSON ground-truth schema, giving us roughly 800 curated samples. We shuffled the dataset using a fixed random seed of 42 and split it 80-10-10, yielding 79 held-out test receipts. Now, I'll pass it to Joshua to present our baseline findings and evaluation framework."

---

## SLIDE 9: Baseline Results — Pre-Fine-Tuning (<5B SLMs)
**Speaker:** Joshua Garcia (7:30 – 8:45)

### Slide Content:
* **Zero-Shot Evaluation on Held-Out Test Set ($N = 79$ Receipts):**

| Model (<5B Parameters) | Valid JSON Syntax (%) | Total Amount Accuracy (%) | Item Price Accuracy (%) |
| :--- | :---: | :---: | :---: |
| **Google Gemma 3n E2B-IT** | 78.48% *(62/79)* | 19.35% | 14.65% |
| **Meta Llama 3.2 3B Instruct** | 83.54% *(66/79)* | 48.48% | 34.42% |
| **Microsoft Phi-4 Mini Instruct** | 93.67% *(74/79)* | 51.35% | 26.10% |
| **Alibaba Qwen 3.5 4B** | **100.00% *(79/79)*** | **72.15%** | **49.28%** |

* *Additional Scaling Exploration:* Preliminary zero-shot runs also conducted on **Llama 3.1 8B** and **Gemma 2 9B** across both **PaddleOCR** and **Tesseract** to benchmark parameter scaling vs. OCR quality.

### Visual / Layout Suggestion:
* Display the **4-Model Comparison Table** prominently (or as a grouped bar chart with 3 colored bars per model: Blue = JSON Validity, Orange = Total Accuracy, Red = Item Price Accuracy).
* Highlight the **Alibaba Qwen 3.5 4B** row in bold green/gold as the top baseline performer.

### Speaker Notes (Joshua):
> "Thanks, Manny. Before running QLoRA fine-tuning, we established a rigorous zero-shot baseline across four state-of-the-art instruction-tuned models under 5 billion parameters on our 79 test receipts. We measured three core metrics: how often the model outputs syntactically valid JSON, how accurately it extracts the grand total, and how accurately it extracts individual line-item prices.
> 
> Looking at the table, we see a clear hierarchy. Google's Gemma 3n E2B struggled the most, producing valid JSON 78.5% of the time with under 20% accuracy on totals. Llama 3.2 3B and Microsoft's Phi-4 Mini performed significantly better on totals—around 48% to 51%—with Llama 3.2 edging out Phi-4 on item prices at 34.4%. The clear winner out-of-the-box is Alibaba's Qwen 3.5 4B, which achieved a perfect 100% JSON validity rate, 72.15% accuracy on grand totals, and 49.28% on item prices. We also have preliminary scaling runs in our repository for 8B and 9B models—specifically Llama 3.1 8B and Gemma 2 9B—across both PaddleOCR and Tesseract."

---

## SLIDE 10: Key Baseline Takeaways — Syntax $\neq$ Accuracy
**Speaker:** Joshua Garcia (8:45 – 9:30)

### Slide Content:
* **Takeaway 1: Valid JSON Syntax Does Not Guarantee Financial Accuracy**
  * Phi-4 Mini (93.7% valid JSON) and Qwen 3.5 4B (100% valid JSON) mastered structural formatting, yet still missed roughly **28% to 74% of financial values**.
* **Takeaway 2: Line-Item Extraction is the Primary Bottleneck**
  * Even our strongest baseline model (**Qwen 3.5 4B**) achieved **<50% accuracy (49.28%)** on individual item prices.
* **Root Causes Identified in Error Analysis:**
  1. **OCR Noise Propagation:** Misread digits or merged columns confuse zero-shot models.
  2. **Loss of 2D Spatial Context:** Flattening multi-column receipt lines causes the LLM to pair an item name with an adjacent quantity or tax number instead of its price.
  3. **Lack of Domain Adaptation:** Zero-shot models guess when receipt layouts deviate from standard templates.

### Visual / Layout Suggestion:
* **Callout Stat Box on Left:** Big visual contrast showing `100% Valid JSON` vs. `49.28% Item Price Accuracy` (Qwen 3.5 4B) with a downward arrow highlighting the "50.7% Semantic Gap."
* **Right Side:** 3 concise icon cards representing the 3 root causes (OCR Noise, Spatial Flattening, No Fine-Tuning).

### Speaker Notes (Joshua):
> "Two critical insights jump out from these baseline experiments. First, valid JSON syntax does not mean accurate financial extraction. Even though Phi-4 Mini and Qwen 3.5 4B nearly perfected JSON formatting, they still failed frequently on the actual numbers inside the JSON.
> 
> Second, extracting individual line items is much harder than finding the grand total. Even our best model, Qwen 3.5 4B, got less than 50% of item prices right. Why? Our error analysis revealed three reasons: OCR character noise, the loss of 2D spatial row alignment when text is flattened into a prompt, and lack of task-specific fine-tuning. However, we also discovered a fourth factor—a flaw in standard exact-match evaluation itself."

---

## SLIDE 11: Evaluation Challenge — The Item Alignment Problem
**Speaker:** Joshua Garcia (9:30 – 10:30)

### Slide Content:
* **The Flaw with Exact String Matching:**
  * Standard evaluation checks if a predicted item key *exactly* matches the ground-truth key before verifying its price.
  * If the LLM drops a minor modifier (or OCR clips a character), exact matching marks the item price as **wrong (0%)**, even when the extracted price is 100% correct!
* **Real Example from Our Test Set:**
  * **Ground Truth:** `{'kopi susu +dingin': 17500, 'nasi goreng +spesial': 22500, 'bakpia kacang h': 4000}`
  * **Model Prediction:** `{'kopi susu': 17500, 'nasi goreng': 22500, 'bakpia kacang h': 4000}`
* **The Consequence:**
  * **All 3 prices (`17500`, `22500`, `4000`) are completely correct.**
  * Yet **Exact Key Matching scores this receipt at 33.3% (1/3)** because the model omitted the modifiers `+dingin` and `+spesial`.

### Visual / Layout Suggestion:
* **Side-by-Side Diff Table:**
  | Ground Truth Key | Predicted Key | Extracted Price | Exact Match Score | Actual Price Accuracy |
  | :--- | :--- | :---: | :---: | :---: |
  | `kopi susu` **`+dingin`** | `kopi susu` | `17500` == `17500` | ❌ **0%** | ✅ **100%** |
  | `nasi goreng` **`+spesial`** | `nasi goreng` | `22500` == `22500` | ❌ **0%** | ✅ **100%** |
  | `bakpia kacang h` | `bakpia kacang h` | `4000` == `4000` | ✅ **100%** | ✅ **100%** |
  | **Total Score** | | | **33.3%** | **100.0%** |

### Speaker Notes (Joshua):
> "Let's look at why evaluating receipt extraction is deceptively tricky. Initially, we used exact dictionary key matching to check item prices. Look at this real example from our dataset on the slide. The receipt has three items: iced milk coffee (`kopi susu +dingin`) for 17,500, special fried rice (`nasi goreng +spesial`) for 22,500, and `bakpia kacang h` for 4,000.
> 
> Our model extracted all three prices—17,500, 22,500, and 4,000—with 100% perfection. However, when formatting the item names, it dropped the modifier tags `+dingin` and `+spesial`. Under exact string matching, the first two keys fail to match, artificially penalizing the model with a 33.3% accuracy score despite getting every single price right!"

---

## SLIDE 12: Robust Evaluation Framework via RapidFuzz
**Speaker:** Joshua Garcia (10:30 – 11:15)

### Slide Content:
* **Our Solution:** Align predicted and ground-truth item names using **RapidFuzz** string similarity *before* evaluating price accuracy.
* **The Research Nuance (Avoiding False Positives):**
  * Overly permissive metrics like `token_set_ratio` treat subset strings as 100% identical.
  * *Danger:* If a receipt has both `"coffee"` ($3.00) and `"coffee large"` ($5.00), `token_set_ratio` can falsely align them and corrupt price evaluation.
* **Multi-Threshold Sensitivity Analysis:**
  * We systematically benchmark two algorithms across three similarity thresholds (**70, 80, and 90**):
    1. **`fuzz.ratio`:** Strict character-level Levenshtein similarity (penalizes length differences).
    2. **`fuzz.token_set_ratio`:** Word-token set overlap (handles word reordering and modifiers).

### Visual / Layout Suggestion:
* **2-Box Comparison Graphic:**
  * **Box A (Desired Match):** `"nasi goreng +spesial"` $\leftrightarrow$ `"nasi goreng"` (Accepted at Threshold $\ge 70$, allowing fair price verification).
  * **Box B (False Positive Trap):** `"coffee large"` ($5.00) $\leftrightarrow$ `"coffee"` ($3.00) (`token_set_ratio` = 100 $\rightarrow$ Dangerous collision! Filtered out by comparing against strict `fuzz.ratio` at Threshold 80/90).

### Speaker Notes (Joshua):
> "To solve this fairly, we built a custom evaluation framework using RapidFuzz to align predicted item names with ground-truth item names before checking price accuracy. 
> 
> However, fuzzy matching introduces a subtle research nuance. If we use an overly permissive metric like `token_set_ratio`, any word subset scores a 100% match. For instance, if a receipt contains both a regular `'coffee'` and a `'coffee large'`, `token_set_ratio` can falsely match them together and misgrade the prices. To ensure scientific rigor, our evaluation suite benchmarks both strict character-level `fuzz.ratio` and `token_set_ratio` across three similarity thresholds—70, 80, and 90—giving us a transparent view of strict versus lenient item alignment."

---

## SLIDE 13: Project Status, Roadmap & Conclusion
**Speaker:** Joshua Garcia (11:15 – 12:00)

### Slide Content:
* **Completed Milestones (✅):**
  * ✅ 6-stage OpenCV image preprocessing & deskewing pipeline.
  * ✅ Dual OCR integration (**PaddleOCR** & **Tesseract**) preserving bounding boxes and confidence scores.
  * ✅ Unified ground-truth dataset (~800 receipts from Zenodo + CORD).
  * ✅ Zero-shot baseline benchmarks across 4 SLMs (<5B) + 8B/9B scaling runs.
  * ✅ Multi-threshold **RapidFuzz** evaluation framework.
* **In Progress & Next Steps (🚀):**
  1. **Execute QLoRA Fine-Tuning:** Train top <5B candidates (e.g., Qwen 3.5 4B, Llama 3.2 3B) and compare against 8B/9B zero-shot models.
  2. **Quantitative OCR Ablation:** Benchmark PaddleOCR vs. Tesseract impact on downstream JSON accuracy.
  3. **Close the Self-Correction Loop:** Integrate the Stage 4 & 5 arithmetic verifier and bounding-box re-extraction in end-to-end testing.
  4. **Preprocessing Robustness:** Enhance receipt boundary detection for white backgrounds and truncated edges.

### Visual / Layout Suggestion:
* **Two-Column Checklist / Progress Bar Layout:**
  * **Left Column (Green Header — Completed):** 5 checked items showing strong foundational progress.
  * **Right Column (Purple/Blue Header — Final Phase Roadmap):** 4 numbered action items leading to the final paper/deliverable.

### Speaker Notes (Joshua):
> "To wrap up, here is where our project stands today. We have completed our OpenCV preprocessing pipeline, integrated both PaddleOCR and Tesseract, unified roughly 800 receipts from Zenodo and CORD into a clean ground-truth dataset, completed our zero-shot SLM baselines, and built our RapidFuzz evaluation framework.
> 
> Moving into the final phase of the semester, we have four clear objectives: first, executing our QLoRA fine-tuning runs on our top <5B models and comparing them against 8B and 9B baselines; second, running a head-to-head ablation between PaddleOCR and Tesseract; third, measuring the exact accuracy boost from our Stage 4 and 5 arithmetic verification and targeted re-extraction loop; and finally, making our contour cropping more robust on white backgrounds. Thank you, and we'd be happy to take any questions!"

---

# Part 3: Bonus Preparation — Anticipated Q&A Questions

In Deep Learning course presentations, professors and peers typically ask 2–3 pointed technical questions. Here is how your team can answer the most likely ones:

1. **"Why use an OCR + Text SLM pipeline instead of an end-to-end Vision-Language Model (VLM) like Qwen-VL or LLaVA?"**
   * **Answer (Sijan/Manny):** *"End-to-end VLMs are much heavier computationally, especially at the image resolutions required to read tiny thermal receipt fonts. More importantly, VLMs operate as a black box—when they misread a price, they don't give you token-level OCR confidence scores or explicit 2D bounding boxes for individual numbers. Our decoupled OCR + SLM design lets us pinpoint low-confidence numeric bounding boxes during Stage 5 and re-crop only those tiny regions."*\

2. **"What happens in Stage 4 if the physical receipt itself has tax already included in the item prices, or an unlabelled fee, so the math doesn't add up even when OCR is 100% right?"**
   * **Answer (Manny):** *"That's why our Stage 5 re-extraction loop includes a strict maximum attempt threshold (and an $\approx$ tolerance margin for rounding). If the math still doesn't reconcile after re-extracting the low-confidence bounding boxes, the pipeline halts, returns the highest-confidence JSON extraction, and attaches a `verification_warning` flag rather than getting stuck in an infinite loop."*

3. **"Looking at your baseline table, Qwen 3.5 4B (100% JSON validity, 72% total accuracy) strongly outperformed the others. Are you going to fine-tune all four models or focus on Qwen?"**
   * **Answer (Joshua):** *"Qwen 3.5 4B is our primary candidate because its strong zero-shot instruction-following means QLoRA can focus on learning spatial receipt layout and item extraction rather than basic JSON syntax. However, fine-tuning at least one weaker model (like Llama 3.2 3B or Phi-4 Mini) alongside Qwen will let us test whether QLoRA closes the gap between architectures."*

---
*If your presentation has a different time limit (e.g., 5 minutes or 20 minutes) or if you would like me to generate the **LaTeX Beamer code** or **Python/Matplotlib code** to plot the baseline bar charts on Slide 9, just let me know!*
