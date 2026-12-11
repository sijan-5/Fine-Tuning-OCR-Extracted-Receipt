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
