# Literature Review & Project References
**Project:** Fine-Tuned LLM-Based Receipt Information Extraction with Consistency-Guided Error Correction  
**Team:** Sijan Bhattarai, Manny Adeniji, Joshua Garcia  

This document tracks the academic literature, benchmark datasets, and technical baselines supporting our receipt extraction pipeline. Each entry includes a summary of the paper, how it connects to our architecture, where to cite it in the IEEE report, and its `\bibitem` entry for Overleaf.

---

## 1. Receipt Datasets & Benchmarks

### [b_sroie] ICDAR2019 Competition on Scanned Receipt OCR and Information Extraction
* **Authors:** Z. Huang et al. (ICDAR 2019)
* **Link:** [arXiv:2103.10213](https://arxiv.org/abs/2103.10213) | [DOI: 10.1109/ICDAR.2019.00244](https://doi.org/10.1109/ICDAR.2019.00244)
* **What it's about:** Introduces the standardized SROIE benchmark dataset of 1,000 scanned receipt images and defines three core tasks: text localization, OCR recognition, and key information extraction for four fields (`company`, `date`, `address`, `total`).
* **Why it's useful for our project:** Establishes the historical baseline for receipt parsing. It shows that even with high text detection accuracy, downstream semantic extraction fails when OCR errors occur or layouts vary—motivating our LLM + consistency verification pipeline.
* **Report Sections:** `Section I (Introduction)`, `Section II (Related Work)`, `Section IV-A (Dataset Collection)`
```latex
\bibitem{b_sroie}
Z. Huang \textit{et al.}, ``ICDAR2019 competition on scanned receipt OCR and information extraction,'' in \textit{Proc. Int. Conf. Document Analysis and Recognition (ICDAR)}, 2019, pp. 1516--1520, doi: 10.1109/ICDAR.2019.00244.
```

### [b_cord] CORD: A Consolidated Receipt Dataset for Post-OCR Parsing
* **Authors:** S. Park et al. (NeurIPS Workshop on Document Intelligence 2019)
* **Link:** [arXiv:1908.07836](https://arxiv.org/abs/1908.07836)
* **What it's about:** Presents a dataset of over 1,000 Indonesian receipts containing fine-grained spatial bounding boxes and hierarchical semantic labels (e.g., menu items, unit prices, quantities, subtotals, taxes, and totals) specifically designed to bridge the gap between raw OCR and structured parsing.
* **Why it's useful for our project:** CORD is one of our primary data sources. Citing it allows us to explain why its native box-level semantic annotations had to be normalized and merged with the Zenodo dataset into our unified, flat-to-nested JSON schema for generative LLM training.
* **Report Sections:** `Section II (Related Work)`, `Section IV-A (Dataset Collection)`
```latex
\bibitem{b_cord}
S. Park \textit{et al.}, ``CORD: A consolidated receipt dataset for post-OCR parsing,'' in \textit{Proc. NeurIPS Workshop on Document Intelligence}, 2019.
```

---

## 2. Multimodal Document AI & Layout-Aware Transformers

### [b_docllm] DocLLM: A Layout-Aware Generative Language Model for Multimodal Document Understanding
* **Authors:** D. Wang et al. (ACL 2024)
* **Link:** [arXiv:2401.00908](https://arxiv.org/abs/2401.00908) | [ACL Anthology](https://aclanthology.org/2024.acl-long.463/)
* **What it's about:** Proposes a lightweight extension to generative LLMs that incorporates spatial layout structure using bounding box coordinates via disentangled spatial attention, avoiding expensive vision encoders.
* **Why it's useful for our project:** Demonstrates that spatial alignment between item names and prices is critical in financial documents. We contrast DocLLM's architectural modifications with our approach: keeping the SLM text-only for lightweight inference, while using OCR bounding boxes post-hoc for targeted error localization.
* **Report Sections:** `Section II (Related Work)`, `Section III (Problem Statement)`
```latex
\bibitem{b_docllm}
D. Wang \textit{et al.}, ``DocLLM: A layout-aware generative language model for multimodal document understanding,'' in \textit{Proc. 62nd Annu. Meeting Assoc. Comput. Linguistics (ACL)}, 2024, pp. 8529--8548.
```

### [b_layoutlmv3] LayoutLMv3: Pre-training for Document AI with Unified Text and Image Masking
* **Authors:** Y. Huang et al. (ACM Multimedia 2022)
* **Link:** [arXiv:2204.08387](https://arxiv.org/abs/2204.08387)
* **What it's about:** A foundational multimodal transformer pre-trained with unified text and image patch masking that jointly learns textual, visual, and 2D layout representations for form and receipt understanding.
* **Why it's useful for our project:** Represents the state-of-the-art discriminative (token-classification) baseline in Document AI. We use this to contrast token-classification architectures against generative instruction-tuned SLMs that output end-to-end structured JSON directly from noisy OCR text.
* **Report Sections:** `Section II (Related Work)`
```latex
\bibitem{b_layoutlmv3}
Y. Huang \textit{et al.}, ``LayoutLMv3: Pre-training for document AI with unified text and image masking,'' in \textit{Proc. 30th ACM Int. Conf. Multimedia (MM)}, 2022, pp. 4083--4091.
```

### [b_donut] OCR-Free Document Understanding Transformer (Donut)
* **Authors:** G. Kim et al. (ECCV 2022)
* **Link:** [arXiv:2111.15664](https://arxiv.org/abs/2111.15664)
* **What it's about:** Proposes an end-to-end vision-encoder text-decoder transformer (Swin Transformer + BART) that maps raw document images directly into structured JSON outputs without an intermediate OCR step.
* **Why it's useful for our project:** Highlights the debate between OCR-free end-to-end models and modular OCR+LLM pipelines. While Donut avoids traditional OCR pipelines, modular OCR+SLM approaches allow us to inspect explicit OCR token confidence scores and bounding boxes to perform localized re-extraction when arithmetic validation fails.
* **Report Sections:** `Section II (Related Work)`, `Section VII (Future Work)`
```latex
\bibitem{b_donut}
G. Kim \textit{et al.}, ``OCR-free document understanding transformer,'' in \textit{Proc. Eur. Conf. Comput. Vision (ECCV)}, 2022, pp. 498--517.
```

---

## 3. Parameter-Efficient Fine-Tuning (PEFT) & Quantization

### [b_lora] LoRA: Low-Rank Adaptation of Large Language Models
* **Authors:** E. J. Hu et al. (ICLR 2022)
* **Link:** [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
* **What it's about:** Freezes pre-trained model weights and injects trainable rank decomposition matrices into each layer of the Transformer architecture, drastically reducing the number of trainable parameters for downstream tasks.
* **Why it's useful for our project:** Provides the mathematical foundation for adapting our $<5\text{B}$ instruction-tuned models to output strict receipt JSON schemas without overfitting our ~800-sample dataset or requiring massive compute clusters.
* **Report Sections:** `Section IV-B (Small Language Model Fine-Tuning)`
```latex
\bibitem{b_lora}
E. J. Hu \textit{et al.}, ``LoRA: Low-rank adaptation of large language models,'' in \textit{Proc. Int. Conf. Learn. Representations (ICLR)}, 2022.
```

### [b_qlora] QLoRA: Efficient Finetuning of Quantized LLMs
* **Authors:** T. Dettmers et al. (NeurIPS 2023)
* **Link:** [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)
* **What it's about:** Introduces 4-bit NormalFloat (NF4) quantization, double quantization, and paged optimizers to backpropagate gradients through a frozen, 4-bit quantized pretrained language model into Low-Rank Adapters without losing 16-bit fine-tuning performance.
* **Why it's useful for our project:** Directly justifies our experimental setup (NF4 quantization, double quantization, BF16/FP16 compute dtype). It supports our core thesis that high-accuracy receipt parsing can be trained and deployed on low-cost consumer GPUs.
* **Report Sections:** `Section I (Introduction)`, `Section IV-B (Small Language Model Fine-Tuning)`, `Section V-C (Model Configuration)`
```latex
\bibitem{b_qlora}
T. Dettmers, A. Pagnoni, A. Holtzman, and L. Zettlemoyer, ``QLoRA: Efficient finetuning of quantized LLMs,'' in \textit{Adv. Neural Inf. Process. Syst. (NeurIPS)}, vol. 36, 2023, pp. 10088--10115.
```

---

## 4. Image Preprocessing & OCR Engines

### [b_otsu] A Threshold Selection Method from Gray-Level Histograms
* **Author:** N. Otsu (IEEE Transactions on Systems, Man, and Cybernetics, 1979)
* **Link:** [DOI: 10.1109/TSMC.1979.4310076](https://doi.org/10.1109/TSMC.1979.4310076)
* **What it's about:** The classic computer vision algorithm that automatically performs clustering-based image thresholding to convert a gray-level image into a binary image by maximizing inter-class variance.
* **Why it's useful for our project:** Directly cites the binarization step in our OpenCV receipt cropping pipeline (`image_preprocess_core.py`) before morphological closing and contour detection.
* **Report Sections:** `Section IV-A (Image Preprocessing and OCR Extraction)`
```latex
\bibitem{b_otsu}
N. Otsu, ``A threshold selection method from gray-level histograms,'' \textit{IEEE Trans. Syst., Man, Cybern.}, vol. 9, no. 1, pp. 62--66, Jan. 1979.
```

### [b_paddleocr] PP-OCR: A Practical Ultra Lightweight OCR System
* **Authors:** Y. Du et al. (2020)
* **Link:** [arXiv:2009.09941](https://arxiv.org/abs/2009.09941)
* **What it's about:** Details the PaddleOCR architecture combining Differentiable Binarization (DB) for text detection, direction classification for rotated text, and CRNN for text recognition.
* **Why it's useful for our project:** Cites our primary deep-learning OCR engine (`OCR/paddleocr.py`), which provides the text strings, 2D bounding boxes, and confidence scores required for our downstream spatial error localization.
* **Report Sections:** `Section IV-A (Image Preprocessing and OCR Extraction)`
```latex
\bibitem{b_paddleocr}
Y. Du \textit{et al.}, ``PP-OCR: A practical ultra lightweight OCR system,'' \textit{arXiv preprint arXiv:2009.09941}, 2020.
```

### [b_tesseract] An Overview of the Tesseract OCR Engine
* **Author:** R. Smith (ICDAR 2007)
* **Link:** [DOI: 10.1109/ICDAR.2007.4378687](https://doi.org/10.1109/ICDAR.2007.4378687)
* **What it's about:** Describes the architecture of Google's open-source Tesseract OCR engine, covering connected-component analysis, line/word finding, and adaptive classifiers.
* **Why it's useful for our project:** Serves as our classical OCR baseline (`OCR/tesseractocr.py`) to compare against PaddleOCR and measure how upstream OCR noise degrades downstream LLM JSON extraction.
* **Report Sections:** `Section IV-A (Image Preprocessing and OCR Extraction)`, `Section V (Experimental Setup)`
```latex
\bibitem{b_tesseract}
R. Smith, ``An overview of the Tesseract OCR engine,'' in \textit{Proc. Int. Conf. Document Analysis and Recognition (ICDAR)}, 2007, pp. 629--633.
```

---

## 5. Post-OCR Error Correction & Rule-Guided Verification

### [b_mifsud] Receipt Information Extraction with Joint Multi-Modal Transformer and Rule-Based Model
* **Authors:** X. Mifsud et al. (Machine Learning and Knowledge Extraction, 2025)
* **Link:** [MDPI Link](https://www.mdpi.com/2504-4990/7/4/167)
* **What it's about:** Combines a LayoutLMv3 transformer with a deterministic rule-based correction module to fix misclassified receipt tokens, boosting overall F1 from 95.3% to 98.0%.
* **Why it's useful for our project:** Strongest recent precedent for our hybrid approach. While Mifsud et al. apply rules to token classification on LayoutLMv3, we extend the hybrid concept to generative SLMs using arithmetic invariants ($\sum \text{items} = \text{subtotal}$) and targeted crop re-extraction.
* **Report Sections:** `Section II (Related Work)`, `Section IV-C/D (Arithmetic Consistency & Error Localization)`
```latex
\bibitem{b_mifsud}
X. Mifsud \textit{et al.}, ``Receipt information extraction with joint multi-modal transformer and rule-based model,'' \textit{Mach. Learn. Knowl. Extr.}, vol. 7, no. 4, Art. no. 167, 2025, doi: 10.3390/make7040167.
```

### [b_post_ocr_survey] Survey of Post-OCR Processing Approaches
* **Authors:** T. T. H. Nguyen et al. (ACM Computing Surveys, 2021)
* **Link:** [arXiv:2010.02553](https://arxiv.org/abs/2010.02553)
* **What it's about:** Comprehensive survey categorizing how OCR character and word errors are detected and corrected using lexical, statistical, and neural language model post-processing.
* **Why it's useful for our project:** Frames our pipeline theoretically as a "context-aware neural post-OCR processor" and explains why isolated character misrecognitions (e.g., `8` vs `B`, missed decimals) require domain-specific constraints (like financial arithmetic rules) to detect reliably.
* **Report Sections:** `Section II (Related Work)`, `Section III (Problem Statement)`
```latex
\bibitem{b_post_ocr_survey}
T. T. H. Nguyen, A. Jatowt, M. Coustaty, and A. Doucet, ``Survey of post-OCR processing approaches,'' \textit{ACM Comput. Surv.}, vol. 54, no. 6, pp. 1--37, 2021.
```
