### Category 1: Receipt Datasets & Benchmarks
Use these in **Section I (Introduction)**, **Section II (Related Work)**, and **Section IV (Experimental Setup)** to contextualize receipt understanding benchmarks.

1. **SROIE (ICDAR 2019 Receipt Benchmark)**
   * **Title:** *ICDAR2019 Competition on Scanned Receipt OCR and Information Extraction*
   * **Authors:** Z. Huang et al. (2019)
   * **Link:** [arXiv:2103.10213](https://arxiv.org/abs/2103.10213)
   * **Why cite it:** The foundational baseline competition establishing the 4 standard receipt fields (company, date, address, total).

2. **CORD (Consolidated Receipt Dataset)**
   * **Title:** *CORD: A Consolidated Receipt Dataset for Post-OCR Parsing*
   * **Authors:** S. Park et al. (NeurIPS Workshop 2019)
   * **Link:** [arXiv:1908.07836](https://arxiv.org/abs/1908.07836)
   * **Why cite it:** This is one of your primary data sources; cite this to explain the semantic hierarchy (menu items, prices, subtotal) and why you had to restructure its raw annotations into unified JSON.

---

### Category 2: Document AI & Layout-Aware Models (The Baseline Context)
Use these in **Section II (Related Work)** to contrast heavy multimodal architectures against your lightweight modular SLM approach.

3. **DocLLM (Layout-Aware Generative Document Model)**
   * **Title:** *DocLLM: A Layout-Aware Generative Language Model for Multimodal Document Understanding*
   * **Authors:** D. Wang et al. (ACL 2024)
   * **Link:** [arXiv:2401.00908](https://arxiv.org/abs/2401.00908)
   * **Why cite it:** Explains the importance of spatial bounding box coordinates when parsing visually rich documents with LLMs.

4. **LayoutLMv3 (Pre-trained Multimodal Document Foundation Model)**
   * **Title:** *LayoutLMv3: Pre-training for Document AI with Unified Text and Image Masking*
   * **Authors:** Y. Huang et al. (ACM MM 2022)
   * **Link:** [arXiv:2204.08387](https://arxiv.org/abs/2204.08387)
   * **Why cite it:** Represents the standard state-of-the-art vision-text transformer baseline for token classification, which you contrast with generative text-to-JSON models.

5. **Donut (OCR-Free Document Understanding)**
   * **Title:** *OCR-free Document Understanding Transformer*
   * **Authors:** G. Kim et al. (ECCV 2022)
   * **Link:** [arXiv:2111.15664](https://arxiv.org/abs/2111.15664)
   * **Why cite it:** Contrast their end-to-end image-to-text approach with your modular pipeline (OpenCV Preprocessing + PaddleOCR + Small Language Model).

---

### Category 3: Parameter-Efficient Fine-Tuning (PEFT) & Quantization
Use these in **Section III (Technical Approach)** and **Section IV (Experimental Setup)** to justify how you run and train models $\le 4\text{B}$ on constrained hardware.

6. **LoRA**
   * **Title:** *LoRA: Low-Rank Adaptation of Large Language Models*
   * **Authors:** E. J. Hu et al. (ICLR 2022)
   * **Link:** [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
   * **Why cite it:** The core math behind adapter-based parameter-efficient fine-tuning.

7. **QLoRA**
   * **Title:** *QLoRA: Efficient Finetuning of Quantized LLMs*
   * **Authors:** T. Dettmers et al. (NeurIPS 2023)
   * **Link:** [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)
   * **Why cite it:** Justifies using 4-bit NormalFloat (NF4) quantization and double quantization to fine-tune SLMs within limited VRAM budgets.

---

### Category 4: OCR Engines
Use these in **Section III-A/B (Image Preprocessing & OCR Layer)**.

8. **PaddleOCR (PP-OCR System)**
   * **Title:** *PP-OCR: A Practical Ultra Lightweight OCR System*
   * **Authors:** Y. Du et al. (2020)
   * **Link:** [arXiv:2009.09941](https://arxiv.org/abs/2009.09941)
   * **Why cite it:** Technical justification for using PaddleOCR (DBNet detector + CRNN recognizer) as your primary OCR engine.

9. **Tesseract OCR**
   * **Title:** *An Overview of the Tesseract OCR Engine*
   * **Author:** R. Smith (ICDAR 2007)
   * **Link:** [IEEE Xplore (DOI: 10.1109/ICDAR.2007.4378687)](https://ieeexplore.ieee.org/document/4378687)
   * **Why cite it:** Cites your baseline comparative OCR engine.

---

### Category 5: Post-OCR Correction & Hybrid Error Handling
Use these in **Section II (Related Work)** and **Section III-E (Consistency Verification)** to justify your rule-based arithmetic checks and bounding-box re-extraction.

10. **Survey of Post-OCR Error Correction**
    * **Title:** *Survey of Post-OCR Processing Approaches*
    * **Authors:** T. T. H. Nguyen et al. (ACM Computing Surveys, 2021)
    * **Link:** [arXiv:2010.02553](https://arxiv.org/abs/2010.02553)
    * **Why cite it:** Reviews traditional ways OCR errors propagate and how statistical/rule-based post-processors mitigate them.

11. **Hybrid Multi-Modal and Rule-Based Extraction**
    * **Title:** *Receipt Information Extraction with Joint Multi-Modal Transformer and Rule-Based Model*
    * **Authors:** X. Mifsud et al. (Machine Learning and Knowledge Extraction, 2025)
    * **Link:** [MDPI Article](https://www.mdpi.com/2504-4990/7/4/167)
    * **Why cite it:** Directly aligns with your concept of combining neural extractors with deterministic rule-based verification.

---

### Ready-to-Paste IEEE LaTeX `\begin{thebibliography}` Block

Replace the `\begin{thebibliography}` block in your Overleaf document with this complete set:

```latex
\begin{thebibliography}{00}

\bibitem{b_sroie}
Z. Huang \textit{et al.}, ``ICDAR2019 competition on scanned receipt OCR and information extraction,'' in \textit{Proc. Int. Conf. Document Analysis and Recognition (ICDAR)}, 2019, pp. 1516--1520, doi: 10.1109/ICDAR.2019.00244.

\bibitem{b_cord}
S. Park \textit{et al.}, ``CORD: A consolidated receipt dataset for post-OCR parsing,'' in \textit{Proc. NeurIPS Workshop on Document Intelligence}, 2019.

\bibitem{b_docllm}
D. Wang \textit{et al.}, ``DocLLM: A layout-aware generative language model for multimodal document understanding,'' in \textit{Proc. 62nd Annu. Meeting Assoc. Comput. Linguistics (ACL)}, 2024, pp. 8529--8548.

\bibitem{b_layoutlmv3}
Y. Huang \textit{et al.}, ``LayoutLMv3: Pre-training for document AI with unified text and image masking,'' in \textit{Proc. 30th ACM Int. Conf. Multimedia (MM)}, 2022, pp. 4083--4091.

\bibitem{b_donut}
G. Kim \textit{et al.}, ``OCR-free document understanding transformer,'' in \textit{Proc. Eur. Conf. Comput. Vision (ECCV)}, 2022, pp. 498--517.

\bibitem{b_lora}
E. J. Hu \textit{et al.}, ``LoRA: Low-rank adaptation of large language models,'' in \textit{Proc. Int. Conf. Learn. Representations (ICLR)}, 2022.

\bibitem{b_qlora}
T. Dettmers, A. Pagnoni, A. Holtzman, and L. Zettlemoyer, ``QLoRA: Efficient finetuning of quantized LLMs,'' in \textit{Adv. Neural Inf. Process. Syst. (NeurIPS)}, vol. 36, 2023, pp. 10088--10115.

\bibitem{b_paddleocr}
Y. Du \textit{et al.}, ``PP-OCR: A practical ultra lightweight OCR system,'' \textit{arXiv preprint arXiv:2009.09941}, 2020.

\bibitem{b_tesseract}
R. Smith, ``An overview of the Tesseract OCR engine,'' in \textit{Proc. Int. Conf. Document Analysis and Recognition (ICDAR)}, 2007, pp. 629--633.

\bibitem{b_post_ocr_survey}
T. T. H. Nguyen, A. Jatowt, M. Coustaty, and A. Doucet, ``Survey of post-OCR processing approaches,'' \textit{ACM Comput. Surv.}, vol. 54, no. 6, pp. 1--37, 2021.

\bibitem{b_mifsud}
X. Mifsud \textit{et al.}, ``Receipt information extraction with joint multi-modal transformer and rule-based model,'' \textit{Mach. Learn. Knowl. Extr.}, vol. 7, no. 4, Art. no. 167, 2025.

\end{thebibliography}
```
