# DocStruct against other tools, by kind of document

2026-12-25, DocStruct at 2a0b613, `scripts/compare.py`. Rules and limits: `notes.md`, Stage 51.
`docstruct` is DocStruct with PaddleOCR; for Indian languages, with PaddleOCR for English, Tamil and
Telugu and Tesseract for the rest. The `bare_` rows are the OCR engines or the text of the PDF alone.
Verdicts for `docstruct_` and `bare_` rows are not corrected for the number of tools. Suites named
`made_` hold PDFs that we generated; they decide nothing. Seconds per page of `ppstructure` come from
two kinds of machines.

Versions: docling 2.159.2, unstructured 0.27.40 (unstructured-inference 1.6.19), paddleocr 3.8.0 with
paddlex 3.8.0 and paddlepaddle 3.3.1, pymupdf4llm 2.3, easyocr 1.7.2, rapidocr 3.10.1.

## Verdict for DocStruct against each tool

| kind | docling | docling_tesseract | unstructured | ppstructure | pymupdf4llm | easyocr | guard |
|---|---|---|---|---|---|---|---|
| 1 Scanned PDFs | unclear | - | ahead | unclear | ahead | - | docling: unclear, unstructured: unclear, ppstructure: ahead, pymupdf4llm: ahead |
| 2 Complex tables | behind | - | ahead | unclear | ahead | - | docling: behind, unstructured: ahead, ppstructure: behind, pymupdf4llm: unclear |
| 3 Technical manuals | behind | - | unclear | unclear | behind | - | docling: unclear, unstructured: ahead, pymupdf4llm: unclear |
| 4 Forms | ahead | - | ahead | unclear | ahead | - | docling: unclear, unstructured: ahead, ppstructure: ahead, pymupdf4llm: ahead |
| 5 Reports with figures | behind | - | behind | unclear | unclear | - | docling: unclear, unstructured: ahead, ppstructure: ahead, pymupdf4llm: unclear |
| 6 Magazines, newspapers | behind | - | unclear | unclear | ahead | - | docling: behind, unstructured: behind, ppstructure: behind, pymupdf4llm: unclear |
| 7 Presentations | unclear | - | unclear | unclear | unclear | - | docling: unclear, unstructured: unclear, ppstructure: unclear, pymupdf4llm: unclear |
| 8 Mixed content | unclear | - | unclear | ahead | unclear | - | docling: unclear, unstructured: unclear, ppstructure: unclear, pymupdf4llm: unclear |
| Indian languages | - | unclear | unclear | unclear | unclear | behind | docling_tesseract: unclear, unstructured: unclear, ppstructure: ahead, pymupdf4llm: ahead, easyocr: ahead |

### 1 Scanned PDFs: passage_read on scans_real (decides)

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.741 | -0.031 [-0.055, -0.009] | unclear | 98 | 0 | 0 | 5.0 |
| bare_paddle | 0.711 | -0.001 [-0.014, +0.011] | level | 98 | 0 | 0 | 2.1 |
| docstruct_paddle | 0.710 | +0.000 [+0.000, +0.000] | level | 98 | 0 | 0 | 1.6 |
| docstruct | 0.710 |  |  | 98 | 0 | 0 | 1.6 |
| ppstructure | 0.663 | +0.048 [+0.003, +0.099] | unclear | 97 | 1 | 0 | 138.4 |
| pymupdf4llm | 0.564 | +0.146 [+0.117, +0.176] | ahead | 98 | 0 | 0 | 10.1 |
| bare_tesseract | 0.462 | +0.248 [+0.195, +0.305] | ahead | 98 | 0 | 0 | 4.3 |
| unstructured | 0.459 | +0.251 [+0.182, +0.326] | ahead | 98 | 0 | 0 | 10.4 |
| docstruct_tesseract | 0.404 | +0.306 [+0.257, +0.358] | ahead | 98 | 0 | 0 | 4.7 |

### 1 Scanned PDFs: word_f1 on scans_made (guard)

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| bare_paddle | 0.914 | -0.014 [-0.040, +0.004] | unclear | 67 | 0 | 0 | 2.0 |
| docling | 0.911 | -0.010 [-0.050, +0.019] | unclear | 67 | 0 | 0 | 4.3 |
| docstruct_paddle | 0.901 | +0.000 [+0.000, +0.000] | level | 67 | 0 | 0 | 3.3 |
| docstruct | 0.901 |  |  | 67 | 0 | 0 | 3.3 |
| docstruct_tesseract | 0.884 | +0.017 [-0.001, +0.037] | unclear | 67 | 0 | 0 | 2.4 |
| bare_tesseract | 0.883 | +0.018 [+0.003, +0.036] | unclear | 67 | 0 | 0 | 2.9 |
| unstructured | 0.863 | +0.038 [+0.005, +0.088] | unclear | 67 | 0 | 0 | 5.5 |
| ppstructure | 0.818 | +0.086 [+0.033, +0.134] | ahead | 66 | 2 | 0 | 142.7 |
| pymupdf4llm | 0.735 | +0.166 [+0.110, +0.231] | ahead | 67 | 0 | 0 | 9.9 |

### 2 Complex tables: teds on tables_crops (decides)

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.746 | -0.155 [-0.208, -0.107] | behind | 160 | 0 | 0 | 4.3 |
| docstruct_paddle | 0.591 | +0.000 [+0.000, +0.000] | level | 160 | 0 | 0 | 1.5 |
| docstruct | 0.591 |  |  | 160 | 0 | 0 | 1.5 |
| ppstructure | 0.563 | +0.028 [-0.033, +0.088] | unclear | 160 | 0 | 0 | 29.1 |
| docstruct_tesseract | 0.437 | +0.155 [+0.115, +0.193] | ahead | 160 | 0 | 0 | 0.6 |
| pymupdf4llm | 0.353 | +0.238 [+0.161, +0.314] | ahead | 160 | 0 | 0 | 2.4 |
| unstructured | 0.328 | +0.263 [+0.202, +0.323] | ahead | 160 | 0 | 0 | 3.7 |
| bare_paddle | 0.000 | +0.591 [+0.542, +0.638] | ahead | 160 | 0 | 0 | 1.1 |
| bare_tesseract | 0.000 | +0.591 [+0.542, +0.638] | ahead | 160 | 0 | 0 | 0.5 |

### 2 Complex tables: cell_tests on tables_real (guard)

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.782 | -0.199 [-0.278, -0.127] | behind | 160 | 0 | 0 | 7.1 |
| ppstructure | 0.723 | -0.143 [-0.236, -0.048] | behind | 159 | 1 | 0 | 115.2 |
| pymupdf4llm | 0.681 | -0.098 [-0.189, -0.007] | unclear | 160 | 0 | 0 | 0.8 |
| docstruct_paddle | 0.583 | +0.000 [+0.000, +0.000] | level | 160 | 0 | 0 | 0.1 |
| docstruct | 0.583 |  |  | 160 | 0 | 0 | 0.1 |
| docstruct_tesseract | 0.579 | +0.004 [-0.005, +0.017] | level | 160 | 0 | 0 | 0.1 |
| unstructured | 0.428 | +0.155 [+0.054, +0.255] | ahead | 160 | 0 | 0 | 4.9 |
| bare_paddle | 0.000 | +0.583 [+0.519, +0.649] | ahead | 160 | 0 | 0 | 0.0 |
| bare_tesseract | 0.000 | +0.583 [+0.519, +0.649] | ahead | 160 | 0 | 0 | 0.0 |

### 3 Technical manuals: headings on manuals (decides)

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.890 | -0.169 [-0.249, -0.095] | behind | 102 | 0 | 0 | 0.8 |
| pymupdf4llm | 0.862 | -0.142 [-0.216, -0.069] | behind | 102 | 0 | 0 | 0.4 |
| ppstructure | 0.792 | -0.071 [-0.167, +0.029] | unclear | 102 | 0 | 0 | 58.1 |
| unstructured | 0.790 | -0.069 [-0.153, +0.038] | unclear | 102 | 0 | 0 | 4.4 |
| docstruct_paddle | 0.720 | +0.000 [+0.000, +0.000] | level | 102 | 0 | 0 | 0.1 |
| docstruct | 0.720 |  |  | 102 | 0 | 0 | 0.1 |
| docstruct_tesseract | 0.720 | +0.000 [+0.000, +0.001] | level | 102 | 0 | 0 | 0.1 |
| bare_paddle | 0.000 | +0.720 [+0.651, +0.785] | ahead | 102 | 0 | 0 | 0.0 |
| bare_tesseract | 0.000 | +0.720 [+0.651, +0.785] | ahead | 102 | 0 | 0 | 0.0 |

### 3 Technical manuals: paragraph_in_chunk on manuals (guard)

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docstruct_paddle | 0.997 | +0.000 [+0.000, +0.000] | level | 94 | 0 | 0 | 0.1 |
| docstruct_tesseract | 0.997 | +0.000 [+0.000, +0.000] | level | 94 | 0 | 0 | 0.1 |
| docstruct | 0.997 |  |  | 94 | 0 | 0 | 0.1 |
| pymupdf4llm | 0.983 | +0.014 [-0.006, +0.052] | unclear | 94 | 0 | 0 | 0.4 |
| docling | 0.967 | +0.029 [-0.002, +0.074] | unclear | 94 | 0 | 0 | 0.8 |
| unstructured | 0.918 | +0.078 [+0.038, +0.128] | ahead | 94 | 0 | 0 | 4.4 |
| bare_paddle |  |  |  | 0 | 0 | 0 | 0.0 |
| bare_tesseract |  |  |  | 0 | 0 | 0 | 0.0 |
| ppstructure |  |  |  | 0 | 0 | 0 | 58.1 |

### 4 Forms: answer_after_question on forms (decides)

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docstruct_paddle | 0.617 | +0.000 [+0.000, +0.000] | level | 117 | 0 | 0 | 2.8 |
| docstruct | 0.617 |  |  | 117 | 0 | 0 | 2.8 |
| ppstructure | 0.555 | +0.062 [+0.017, +0.109] | unclear | 117 | 0 | 0 | 75.3 |
| docling | 0.542 | +0.075 [+0.029, +0.124] | ahead | 117 | 0 | 0 | 3.1 |
| bare_tesseract | 0.541 | +0.076 [+0.044, +0.111] | ahead | 117 | 0 | 0 | 1.2 |
| docstruct_tesseract | 0.461 | +0.155 [+0.126, +0.184] | ahead | 117 | 0 | 0 | 1.1 |
| unstructured | 0.460 | +0.156 [+0.117, +0.198] | ahead | 117 | 0 | 0 | 5.1 |
| pymupdf4llm | 0.456 | +0.161 [+0.120, +0.203] | ahead | 117 | 0 | 0 | 4.5 |
| bare_paddle | 0.393 | +0.223 [+0.184, +0.263] | ahead | 117 | 0 | 0 | 2.8 |

### 4 Forms: word_f1 on forms (guard)

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| bare_paddle | 0.913 | -0.003 [-0.009, +0.003] | level | 119 | 0 | 0 | 2.8 |
| docstruct_paddle | 0.910 | +0.000 [+0.000, +0.000] | level | 119 | 0 | 0 | 2.8 |
| docstruct | 0.910 |  |  | 119 | 0 | 0 | 2.8 |
| docling | 0.894 | +0.015 [+0.001, +0.031] | unclear | 119 | 0 | 0 | 3.1 |
| bare_tesseract | 0.857 | +0.053 [+0.042, +0.064] | ahead | 119 | 0 | 0 | 1.2 |
| docstruct_tesseract | 0.850 | +0.060 [+0.047, +0.073] | ahead | 119 | 0 | 0 | 1.1 |
| pymupdf4llm | 0.835 | +0.075 [+0.059, +0.091] | ahead | 119 | 0 | 0 | 4.5 |
| unstructured | 0.767 | +0.143 [+0.119, +0.168] | ahead | 119 | 0 | 0 | 5.1 |
| ppstructure | 0.762 | +0.148 [+0.117, +0.182] | ahead | 119 | 0 | 0 | 75.3 |

### 5 Reports with figures: captions on figures (decides)

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.782 | -0.299 [-0.422, -0.176] | behind | 119 | 0 | 0 | 2.4 |
| unstructured | 0.679 | -0.196 [-0.332, -0.071] | behind | 119 | 0 | 0 | 2.8 |
| pymupdf4llm | 0.609 | -0.126 [-0.232, -0.016] | unclear | 119 | 0 | 0 | 0.5 |
| ppstructure | 0.554 | -0.071 [-0.171, +0.034] | unclear | 119 | 0 | 0 | 95.9 |
| docstruct_paddle | 0.483 | +0.000 [+0.000, +0.000] | level | 119 | 0 | 0 | 0.2 |
| docstruct_tesseract | 0.483 | +0.000 [+0.000, +0.000] | level | 119 | 0 | 0 | 0.1 |
| docstruct | 0.483 |  |  | 119 | 0 | 0 | 0.2 |
| bare_paddle | 0.000 | +0.483 [+0.354, +0.627] | ahead | 119 | 0 | 0 | 0.0 |
| bare_tesseract | 0.000 | +0.483 [+0.354, +0.627] | ahead | 119 | 0 | 0 | 0.0 |

### 5 Reports with figures: figure_words on figures (guard)

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| bare_paddle | 0.981 | -0.077 [-0.101, -0.055] | behind | 65 | 0 | 0 | 0.0 |
| bare_tesseract | 0.981 | -0.077 [-0.101, -0.055] | behind | 65 | 0 | 0 | 0.0 |
| docstruct_paddle | 0.903 | +0.000 [+0.000, +0.000] | level | 65 | 0 | 0 | 0.2 |
| docstruct_tesseract | 0.903 | +0.000 [+0.000, +0.000] | level | 65 | 0 | 0 | 0.1 |
| docstruct | 0.903 |  |  | 65 | 0 | 0 | 0.2 |
| pymupdf4llm | 0.896 | +0.007 [-0.037, +0.053] | unclear | 65 | 0 | 0 | 0.5 |
| docling | 0.870 | +0.033 [-0.039, +0.131] | unclear | 65 | 0 | 0 | 2.4 |
| unstructured | 0.773 | +0.131 [+0.023, +0.233] | ahead | 65 | 0 | 0 | 2.8 |
| ppstructure | 0.511 | +0.392 [+0.311, +0.485] | ahead | 65 | 0 | 0 | 95.9 |

### 6 Magazines, newspapers: ordered_pairs on magazines (decides)

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.863 | -0.085 [-0.159, -0.025] | behind | 59 | 0 | 0 | 8.3 |
| unstructured | 0.844 | -0.065 [-0.153, +0.018] | unclear | 59 | 0 | 0 | 8.3 |
| ppstructure | 0.826 | -0.048 [-0.133, +0.021] | unclear | 59 | 0 | 0 | 101.3 |
| bare_tesseract | 0.795 | -0.017 [-0.070, +0.046] | unclear | 59 | 0 | 0 | 2.1 |
| docstruct_paddle | 0.778 | +0.000 [+0.000, +0.000] | level | 59 | 0 | 0 | 5.3 |
| docstruct | 0.778 |  |  | 59 | 0 | 0 | 5.3 |
| docstruct_tesseract | 0.736 | +0.043 [+0.005, +0.094] | unclear | 59 | 0 | 0 | 3.1 |
| pymupdf4llm | 0.551 | +0.227 [+0.057, +0.412] | ahead | 59 | 0 | 0 | 10.2 |
| bare_paddle | 0.331 | +0.448 [+0.311, +0.568] | ahead | 59 | 0 | 0 | 5.1 |

### 6 Magazines, newspapers: no_leak on magazines (guard)

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| ppstructure | 0.925 | -0.451 [-0.619, -0.279] | behind | 55 | 0 | 0 | 101.3 |
| docling | 0.859 | -0.385 [-0.554, -0.214] | behind | 55 | 0 | 0 | 8.3 |
| unstructured | 0.739 | -0.265 [-0.473, -0.027] | behind | 55 | 0 | 0 | 8.3 |
| pymupdf4llm | 0.679 | -0.205 [-0.409, +0.026] | unclear | 55 | 0 | 0 | 10.2 |
| docstruct_tesseract | 0.605 | -0.131 [-0.284, +0.042] | unclear | 55 | 0 | 0 | 3.1 |
| docstruct_paddle | 0.474 | +0.000 [+0.000, +0.000] | level | 55 | 0 | 0 | 5.3 |
| docstruct | 0.474 |  |  | 55 | 0 | 0 | 5.3 |
| bare_tesseract | 0.252 | +0.222 [+0.048, +0.405] | ahead | 55 | 0 | 0 | 2.1 |
| bare_paddle | 0.106 | +0.368 [+0.227, +0.520] | ahead | 55 | 0 | 0 | 5.1 |

### 7 Presentations: headings on slides (decides)

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.762 | -0.109 [-0.252, +0.052] | unclear | 42 | 0 | 0 | 3.5 |
| ppstructure | 0.681 | -0.027 [-0.186, +0.125] | unclear | 42 | 0 | 0 | 52.3 |
| docstruct_paddle | 0.654 | +0.000 [+0.000, +0.000] | level | 42 | 0 | 0 | 0.8 |
| docstruct | 0.654 |  |  | 42 | 0 | 0 | 0.8 |
| docstruct_tesseract | 0.626 | +0.027 [-0.010, +0.073] | unclear | 42 | 0 | 0 | 1.0 |
| unstructured | 0.574 | +0.080 [-0.212, +0.346] | unclear | 42 | 0 | 0 | 4.8 |
| pymupdf4llm | 0.460 | +0.193 [-0.017, +0.432] | unclear | 42 | 0 | 0 | 2.0 |
| bare_paddle | 0.000 | +0.654 [+0.502, +0.808] | ahead | 42 | 0 | 0 | 0.8 |
| bare_tesseract | 0.000 | +0.654 [+0.502, +0.808] | ahead | 42 | 0 | 0 | 0.8 |

### 7 Presentations: ordered_pairs on slides (guard)

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| bare_paddle | 0.971 | -0.038 [-0.104, +0.000] | unclear | 35 | 0 | 0 | 0.8 |
| pymupdf4llm | 0.942 | -0.009 [-0.113, +0.071] | unclear | 35 | 0 | 0 | 2.0 |
| docstruct_paddle | 0.933 | +0.000 [+0.000, +0.000] | level | 35 | 0 | 0 | 0.8 |
| docstruct | 0.933 |  |  | 35 | 0 | 0 | 0.8 |
| ppstructure | 0.926 | +0.008 [-0.108, +0.124] | unclear | 35 | 0 | 0 | 52.3 |
| unstructured | 0.900 | +0.033 [-0.097, +0.162] | unclear | 35 | 0 | 0 | 4.8 |
| bare_tesseract | 0.894 | +0.039 [-0.060, +0.141] | unclear | 35 | 0 | 0 | 0.8 |
| docling | 0.886 | +0.047 [-0.099, +0.221] | unclear | 35 | 0 | 0 | 3.5 |
| docstruct_tesseract | 0.862 | +0.071 [+0.000, +0.162] | unclear | 35 | 0 | 0 | 1.0 |

### 8 Mixed content: ordered_pairs on mixed (decides)

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| bare_tesseract | 0.910 | -0.062 [-0.101, -0.024] | behind | 84 | 0 | 0 | 1.6 |
| unstructured | 0.887 | -0.039 [-0.099, +0.014] | unclear | 84 | 0 | 0 | 4.4 |
| docling | 0.882 | -0.034 [-0.091, +0.025] | unclear | 84 | 0 | 0 | 7.4 |
| docstruct_tesseract | 0.880 | -0.033 [-0.077, +0.012] | unclear | 84 | 0 | 0 | 2.3 |
| docstruct_paddle | 0.848 | +0.000 [+0.000, +0.000] | level | 84 | 0 | 0 | 2.6 |
| docstruct | 0.848 |  |  | 84 | 0 | 0 | 2.6 |
| pymupdf4llm | 0.793 | +0.055 [-0.026, +0.138] | unclear | 84 | 0 | 0 | 10.1 |
| ppstructure | 0.741 | +0.132 [+0.046, +0.225] | ahead | 69 | 15 | 0 | 214.6 |
| bare_paddle | 0.619 | +0.229 [+0.161, +0.303] | ahead | 84 | 0 | 0 | 4.0 |

### 8 Mixed content: word_f1 on mixed (guard)

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| bare_paddle | 0.886 | -0.007 [-0.019, +0.001] | level | 43 | 0 | 0 | 4.0 |
| docstruct_paddle | 0.879 | +0.000 [+0.000, +0.000] | level | 43 | 0 | 0 | 2.6 |
| docstruct | 0.879 |  |  | 43 | 0 | 0 | 2.6 |
| docling | 0.877 | +0.002 [-0.020, +0.028] | unclear | 43 | 0 | 0 | 7.4 |
| docstruct_tesseract | 0.865 | +0.015 [-0.010, +0.050] | unclear | 43 | 0 | 0 | 2.3 |
| bare_tesseract | 0.858 | +0.022 [-0.001, +0.053] | unclear | 43 | 0 | 0 | 1.6 |
| unstructured | 0.849 | +0.030 [+0.002, +0.069] | unclear | 43 | 0 | 0 | 4.4 |
| pymupdf4llm | 0.834 | +0.045 [+0.018, +0.086] | unclear | 43 | 0 | 0 | 10.1 |
| ppstructure | 0.775 | +0.103 [+0.012, +0.193] | unclear | 42 | 15 | 0 | 214.6 |

### Indian languages: characters on indic (decides)

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| easyocr | 0.809 | -0.080 [-0.117, -0.044] | behind | 360 | 80 | 160 | 3.7 |
| bare_tesseract | 0.737 | -0.049 [-0.066, -0.031] | behind | 600 | 0 | 0 | 0.3 |
| unstructured | 0.729 | -0.040 [-0.068, -0.012] | unclear | 600 | 0 | 0 | 1.7 |
| docling_tesseract | 0.714 | -0.026 [-0.054, +0.003] | unclear | 600 | 0 | 0 | 1.8 |
| docstruct | 0.688 |  |  | 600 | 0 | 0 | 0.5 |
| docstruct_tesseract | 0.657 | +0.032 [+0.019, +0.046] | unclear | 600 | 0 | 0 | 0.4 |
| pymupdf4llm | 0.655 | +0.033 [+0.006, +0.061] | unclear | 600 | 0 | 0 | 0.8 |
| ppstructure | 0.618 | +0.044 [-0.009, +0.095] | unclear | 320 | 0 | 280 | 61.7 |
| bare_paddle | 0.588 | +0.146 [+0.099, +0.194] | ahead | 280 | 0 | 320 | 0.6 |
| docstruct_paddle | 0.582 | +0.152 [+0.106, +0.199] | ahead | 280 | 0 | 320 | 0.7 |

### Indian languages: word_f1 on indic (guard)

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| bare_tesseract | 0.641 | -0.001 [-0.015, +0.014] | level | 600 | 0 | 0 | 0.3 |
| docstruct | 0.640 |  |  | 600 | 0 | 0 | 0.5 |
| unstructured | 0.638 | +0.002 [-0.021, +0.027] | unclear | 600 | 0 | 0 | 1.7 |
| docstruct_tesseract | 0.638 | +0.003 [-0.010, +0.017] | level | 600 | 0 | 0 | 0.4 |
| docling_tesseract | 0.610 | +0.030 [+0.006, +0.056] | unclear | 600 | 0 | 0 | 1.8 |
| easyocr | 0.605 | +0.104 [+0.068, +0.140] | ahead | 360 | 80 | 160 | 3.7 |
| pymupdf4llm | 0.523 | +0.118 [+0.094, +0.143] | ahead | 600 | 0 | 0 | 0.8 |
| docstruct_paddle | 0.495 | +0.179 [+0.139, +0.221] | ahead | 280 | 0 | 320 | 0.7 |
| bare_paddle | 0.481 | +0.193 [+0.153, +0.236] | ahead | 280 | 0 | 320 | 0.6 |
| ppstructure | 0.306 | +0.309 [+0.254, +0.364] | ahead | 320 | 0 | 280 | 61.7 |

## Every other measure


### order_tests on scans_real

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.366 | -0.019 [-0.098, +0.056] | unclear | 83 | 0 | 0 | 5.0 |
| docstruct_paddle | 0.347 | +0.000 [+0.000, +0.000] | level | 83 | 0 | 0 | 1.6 |
| docstruct | 0.347 |  |  | 83 | 0 | 0 | 1.6 |
| ppstructure | 0.317 | +0.035 [-0.072, +0.148] | unclear | 82 | 1 | 0 | 138.4 |
| bare_paddle | 0.285 | +0.062 [+0.022, +0.110] | ahead | 83 | 0 | 0 | 2.1 |
| bare_tesseract | 0.279 | +0.068 [+0.000, +0.140] | unclear | 83 | 0 | 0 | 4.3 |
| unstructured | 0.272 | +0.075 [-0.006, +0.164] | unclear | 83 | 0 | 0 | 10.4 |
| docstruct_tesseract | 0.221 | +0.127 [+0.067, +0.195] | ahead | 83 | 0 | 0 | 4.7 |
| pymupdf4llm | 0.176 | +0.172 [+0.074, +0.272] | ahead | 83 | 0 | 0 | 10.1 |

### word_f1 on figures

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| bare_paddle | 0.956 | -0.042 [-0.081, -0.012] | unclear | 98 | 0 | 0 | 0.0 |
| bare_tesseract | 0.956 | -0.042 [-0.081, -0.012] | unclear | 98 | 0 | 0 | 0.0 |
| docling | 0.915 | -0.001 [-0.046, +0.044] | unclear | 98 | 0 | 0 | 2.4 |
| docstruct_tesseract | 0.915 | -0.001 [-0.002, -0.000] | level | 98 | 0 | 0 | 0.1 |
| pymupdf4llm | 0.914 | -0.001 [-0.029, +0.030] | unclear | 98 | 0 | 0 | 0.5 |
| docstruct_paddle | 0.914 | +0.000 [+0.000, +0.000] | level | 98 | 0 | 0 | 0.2 |
| docstruct | 0.914 |  |  | 98 | 0 | 0 | 0.2 |
| unstructured | 0.896 | +0.017 [-0.009, +0.041] | unclear | 98 | 0 | 0 | 2.8 |
| ppstructure | 0.791 | +0.123 [+0.090, +0.163] | ahead | 98 | 0 | 0 | 95.9 |

### headings on figures

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.834 | -0.341 [-0.511, -0.207] | behind | 68 | 0 | 0 | 2.4 |
| unstructured | 0.764 | -0.270 [-0.430, -0.112] | behind | 68 | 0 | 0 | 2.8 |
| pymupdf4llm | 0.747 | -0.254 [-0.392, -0.122] | behind | 68 | 0 | 0 | 0.5 |
| ppstructure | 0.704 | -0.211 [-0.392, -0.045] | behind | 68 | 0 | 0 | 95.9 |
| docstruct_paddle | 0.493 | +0.000 [+0.000, +0.000] | level | 68 | 0 | 0 | 0.2 |
| docstruct_tesseract | 0.493 | +0.000 [+0.000, +0.000] | level | 68 | 0 | 0 | 0.1 |
| docstruct | 0.493 |  |  | 68 | 0 | 0 | 0.2 |
| bare_paddle | 0.000 | +0.493 [+0.378, +0.611] | ahead | 68 | 0 | 0 | 0.0 |
| bare_tesseract | 0.000 | +0.493 [+0.378, +0.611] | ahead | 68 | 0 | 0 | 0.0 |

### no_leak on figures

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| ppstructure | 0.926 | -0.259 [-0.427, -0.117] | behind | 86 | 0 | 0 | 95.9 |
| pymupdf4llm | 0.899 | -0.232 [-0.398, -0.092] | behind | 86 | 0 | 0 | 0.5 |
| docling | 0.890 | -0.223 [-0.395, -0.078] | behind | 86 | 0 | 0 | 2.4 |
| docstruct_paddle | 0.667 | +0.000 [+0.000, +0.000] | level | 86 | 0 | 0 | 0.2 |
| docstruct_tesseract | 0.667 | +0.000 [+0.000, +0.000] | level | 86 | 0 | 0 | 0.1 |
| docstruct | 0.667 |  |  | 86 | 0 | 0 | 0.2 |
| unstructured | 0.618 | +0.049 [-0.200, +0.291] | unclear | 86 | 0 | 0 | 2.8 |
| bare_paddle | 0.000 | +0.667 [+0.523, +0.791] | ahead | 86 | 0 | 0 | 0.0 |
| bare_tesseract | 0.000 | +0.667 [+0.523, +0.791] | ahead | 86 | 0 | 0 | 0.0 |

### chart_words on made_charts

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| bare_paddle | 1.000 | -0.125 [-0.125, -0.125] | behind | 24 | 0 | 0 | 0.0 |
| docling | 1.000 | -0.125 [-0.125, -0.125] | behind | 24 | 0 | 0 | 1.5 |
| pymupdf4llm | 1.000 | -0.125 [-0.125, -0.125] | behind | 24 | 0 | 0 | 0.3 |
| docstruct_paddle | 0.875 | +0.000 [+0.000, +0.000] | level | 24 | 0 | 0 | 0.0 |
| unstructured | 0.875 | +0.000 [+0.000, +0.000] | level | 24 | 0 | 0 | 2.2 |
| docstruct | 0.875 |  |  | 24 | 0 | 0 | 0.0 |
| ppstructure | 0.443 | +0.432 [+0.281, +0.562] | ahead | 24 | 0 | 0 | 33.7 |

### word_f1 on magazines

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.932 | -0.006 [-0.022, +0.015] | unclear | 60 | 0 | 0 | 8.3 |
| docstruct_paddle | 0.926 | +0.000 [+0.000, +0.000] | level | 60 | 0 | 0 | 5.3 |
| docstruct | 0.926 |  |  | 60 | 0 | 0 | 5.3 |
| bare_paddle | 0.926 | +0.001 [-0.004, +0.005] | level | 60 | 0 | 0 | 5.1 |
| unstructured | 0.915 | +0.011 [-0.013, +0.043] | unclear | 60 | 0 | 0 | 8.3 |
| bare_tesseract | 0.908 | +0.018 [-0.007, +0.053] | unclear | 60 | 0 | 0 | 2.1 |
| docstruct_tesseract | 0.902 | +0.024 [-0.004, +0.063] | unclear | 60 | 0 | 0 | 3.1 |
| ppstructure | 0.849 | +0.078 [+0.039, +0.120] | ahead | 60 | 0 | 0 | 101.3 |
| pymupdf4llm | 0.809 | +0.118 [+0.050, +0.213] | ahead | 60 | 0 | 0 | 10.2 |

### headings on magazines

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.693 | -0.185 [-0.281, -0.103] | behind | 55 | 0 | 0 | 8.3 |
| ppstructure | 0.618 | -0.109 [-0.214, +0.006] | unclear | 55 | 0 | 0 | 101.3 |
| unstructured | 0.570 | -0.061 [-0.165, +0.028] | unclear | 55 | 0 | 0 | 8.3 |
| docstruct_tesseract | 0.519 | -0.010 [-0.062, +0.040] | unclear | 55 | 0 | 0 | 3.1 |
| docstruct_paddle | 0.509 | +0.000 [+0.000, +0.000] | level | 55 | 0 | 0 | 5.3 |
| docstruct | 0.509 |  |  | 55 | 0 | 0 | 5.3 |
| pymupdf4llm | 0.450 | +0.058 [-0.049, +0.156] | unclear | 55 | 0 | 0 | 10.2 |
| bare_paddle | 0.000 | +0.509 [+0.442, +0.569] | ahead | 55 | 0 | 0 | 5.1 |
| bare_tesseract | 0.000 | +0.509 [+0.442, +0.569] | ahead | 55 | 0 | 0 | 2.1 |

### captions on magazines

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.463 | -0.428 [-0.704, -0.112] | behind | 28 | 0 | 0 | 8.3 |
| ppstructure | 0.394 | -0.358 [-0.583, -0.144] | behind | 28 | 0 | 0 | 101.3 |
| unstructured | 0.386 | -0.351 [-0.658, -0.009] | unclear | 28 | 0 | 0 | 8.3 |
| docstruct_tesseract | 0.076 | -0.040 [-0.100, -0.001] | unclear | 28 | 0 | 0 | 3.1 |
| docstruct_paddle | 0.036 | +0.000 [+0.000, +0.000] | level | 28 | 0 | 0 | 5.3 |
| docstruct | 0.036 |  |  | 28 | 0 | 0 | 5.3 |
| pymupdf4llm | 0.022 | +0.014 [-0.062, +0.119] | unclear | 28 | 0 | 0 | 10.2 |
| bare_paddle | 0.000 | +0.036 [+0.000, +0.111] | unclear | 28 | 0 | 0 | 5.1 |
| bare_tesseract | 0.000 | +0.036 [+0.000, +0.111] | unclear | 28 | 0 | 0 | 2.1 |

### teds on magazines

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.542 | -0.116 [-0.396, +0.122] | unclear | 6 | 0 | 0 | 8.3 |
| docstruct_paddle | 0.425 | +0.000 [+0.000, +0.000] | level | 6 | 0 | 0 | 5.3 |
| docstruct | 0.425 |  |  | 6 | 0 | 0 | 5.3 |
| docstruct_tesseract | 0.421 | +0.004 [-0.128, +0.128] | unclear | 6 | 0 | 0 | 3.1 |
| ppstructure | 0.346 | +0.079 [-0.302, +0.568] | unclear | 6 | 0 | 0 | 101.3 |
| unstructured | 0.335 | +0.090 [-0.166, +0.388] | unclear | 6 | 0 | 0 | 8.3 |
| pymupdf4llm | 0.101 | +0.325 [-0.004, +0.669] | unclear | 6 | 0 | 0 | 10.2 |
| bare_paddle | 0.000 | +0.425 [+0.200, +0.686] | ahead | 6 | 0 | 0 | 5.1 |
| bare_tesseract | 0.000 | +0.425 [+0.200, +0.686] | ahead | 6 | 0 | 0 | 2.1 |

### word_f1 on manuals

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| bare_paddle | 0.961 | -0.008 [-0.020, +0.000] | level | 102 | 0 | 0 | 0.0 |
| bare_tesseract | 0.961 | -0.008 [-0.020, +0.000] | level | 102 | 0 | 0 | 0.0 |
| docstruct_tesseract | 0.955 | -0.002 [-0.006, -0.000] | level | 102 | 0 | 0 | 0.1 |
| docstruct_paddle | 0.953 | +0.000 [+0.000, +0.000] | level | 102 | 0 | 0 | 0.1 |
| docstruct | 0.953 |  |  | 102 | 0 | 0 | 0.1 |
| pymupdf4llm | 0.950 | +0.003 [-0.010, +0.021] | unclear | 102 | 0 | 0 | 0.4 |
| docling | 0.942 | +0.011 [-0.001, +0.025] | unclear | 102 | 0 | 0 | 0.8 |
| unstructured | 0.938 | +0.015 [-0.006, +0.051] | unclear | 102 | 0 | 0 | 4.4 |
| ppstructure | 0.871 | +0.082 [+0.049, +0.121] | ahead | 102 | 0 | 0 | 58.1 |

### no_leak on manuals

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.961 | -0.204 [-0.336, -0.097] | behind | 94 | 0 | 0 | 0.8 |
| pymupdf4llm | 0.931 | -0.175 [-0.316, -0.028] | behind | 94 | 0 | 0 | 0.4 |
| ppstructure | 0.904 | -0.147 [-0.280, -0.018] | unclear | 94 | 0 | 0 | 58.1 |
| docstruct_tesseract | 0.761 | -0.005 [-0.012, +0.000] | level | 94 | 0 | 0 | 0.1 |
| docstruct_paddle | 0.756 | +0.000 [+0.000, +0.000] | level | 94 | 0 | 0 | 0.1 |
| docstruct | 0.756 |  |  | 94 | 0 | 0 | 0.1 |
| unstructured | 0.442 | +0.314 [+0.086, +0.516] | ahead | 94 | 0 | 0 | 4.4 |
| bare_paddle | 0.016 | +0.740 [+0.633, +0.833] | ahead | 94 | 0 | 0 | 0.0 |
| bare_tesseract | 0.016 | +0.740 [+0.633, +0.833] | ahead | 94 | 0 | 0 | 0.0 |

### figure_words on manuals

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| unstructured | 0.798 | -0.004 [-0.016, +0.000] | level | 5 | 0 | 0 | 4.4 |
| bare_paddle | 0.797 | -0.003 [-0.010, +0.000] | level | 5 | 0 | 0 | 0.0 |
| bare_tesseract | 0.797 | -0.003 [-0.010, +0.000] | level | 5 | 0 | 0 | 0.0 |
| docstruct_paddle | 0.794 | +0.000 [+0.000, +0.000] | level | 5 | 0 | 0 | 0.1 |
| docstruct_tesseract | 0.794 | +0.000 [+0.000, +0.000] | level | 5 | 0 | 0 | 0.1 |
| docstruct | 0.794 |  |  | 5 | 0 | 0 | 0.1 |
| docling | 0.775 | +0.019 [+0.000, +0.072] | unclear | 5 | 0 | 0 | 0.8 |
| pymupdf4llm | 0.765 | +0.029 [+0.000, +0.109] | unclear | 5 | 0 | 0 | 0.4 |
| ppstructure | 0.574 | +0.220 [+0.034, +0.448] | ahead | 5 | 0 | 0 | 58.1 |

### captions on manuals

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 1.000 | -0.857 [-0.857, -0.857] | behind | 1 | 0 | 0 | 0.8 |
| pymupdf4llm | 1.000 | -0.857 [-0.857, -0.857] | behind | 1 | 0 | 0 | 0.4 |
| unstructured | 1.000 | -0.857 [-0.857, -0.857] | behind | 1 | 0 | 0 | 4.4 |
| ppstructure | 1.000 | -0.857 [-0.857, -0.857] | behind | 1 | 0 | 0 | 58.1 |
| docstruct_paddle | 0.143 | +0.000 [+0.000, +0.000] | level | 1 | 0 | 0 | 0.1 |
| docstruct_tesseract | 0.143 | +0.000 [+0.000, +0.000] | level | 1 | 0 | 0 | 0.1 |
| docstruct | 0.143 |  |  | 1 | 0 | 0 | 0.1 |
| bare_paddle | 0.000 | +0.143 [+0.143, +0.143] | ahead | 1 | 0 | 0 | 0.0 |
| bare_tesseract | 0.000 | +0.143 [+0.143, +0.143] | ahead | 1 | 0 | 0 | 0.0 |

### no_leak on mixed

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.943 | -0.483 [-0.624, -0.346] | behind | 64 | 0 | 0 | 7.4 |
| ppstructure | 0.925 | -0.472 [-0.642, -0.279] | behind | 56 | 15 | 0 | 214.6 |
| pymupdf4llm | 0.735 | -0.276 [-0.442, -0.116] | behind | 64 | 0 | 0 | 10.1 |
| docstruct_tesseract | 0.550 | -0.090 [-0.168, -0.016] | unclear | 64 | 0 | 0 | 2.3 |
| unstructured | 0.483 | -0.024 [-0.197, +0.148] | unclear | 64 | 0 | 0 | 4.4 |
| docstruct_paddle | 0.460 | +0.000 [+0.000, +0.000] | level | 64 | 0 | 0 | 2.6 |
| docstruct | 0.460 |  |  | 64 | 0 | 0 | 2.6 |
| bare_tesseract | 0.108 | +0.352 [+0.223, +0.475] | ahead | 64 | 0 | 0 | 1.6 |
| bare_paddle | 0.044 | +0.416 [+0.301, +0.531] | ahead | 64 | 0 | 0 | 4.0 |

### headings on mixed

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.805 | -0.189 [-0.326, -0.064] | behind | 50 | 0 | 0 | 7.4 |
| unstructured | 0.754 | -0.138 [-0.291, +0.011] | unclear | 50 | 0 | 0 | 4.4 |
| ppstructure | 0.730 | -0.105 [-0.250, +0.035] | unclear | 43 | 15 | 0 | 214.6 |
| docstruct_paddle | 0.616 | +0.000 [+0.000, +0.000] | level | 50 | 0 | 0 | 2.6 |
| docstruct | 0.616 |  |  | 50 | 0 | 0 | 2.6 |
| docstruct_tesseract | 0.590 | +0.026 [-0.026, +0.086] | unclear | 50 | 0 | 0 | 2.3 |
| pymupdf4llm | 0.547 | +0.069 [-0.079, +0.218] | unclear | 50 | 0 | 0 | 10.1 |
| bare_paddle | 0.000 | +0.616 [+0.510, +0.717] | ahead | 50 | 0 | 0 | 4.0 |
| bare_tesseract | 0.000 | +0.616 [+0.510, +0.717] | ahead | 50 | 0 | 0 | 1.6 |

### captions on mixed

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.692 | -0.294 [-0.552, -0.016] | unclear | 22 | 0 | 0 | 7.4 |
| ppstructure | 0.544 | -0.146 [-0.388, +0.094] | unclear | 22 | 15 | 0 | 214.6 |
| docstruct_tesseract | 0.420 | -0.022 [-0.065, +0.010] | unclear | 22 | 0 | 0 | 2.3 |
| docstruct_paddle | 0.398 | +0.000 [+0.000, +0.000] | level | 22 | 0 | 0 | 2.6 |
| docstruct | 0.398 |  |  | 22 | 0 | 0 | 2.6 |
| unstructured | 0.384 | +0.014 [-0.246, +0.272] | unclear | 22 | 0 | 0 | 4.4 |
| pymupdf4llm | 0.208 | +0.190 [-0.089, +0.458] | unclear | 22 | 0 | 0 | 10.1 |
| bare_paddle | 0.000 | +0.398 [+0.232, +0.574] | ahead | 22 | 0 | 0 | 4.0 |
| bare_tesseract | 0.000 | +0.398 [+0.232, +0.574] | ahead | 22 | 0 | 0 | 1.6 |

### teds on mixed

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.804 | -0.286 [-0.577, +0.021] | unclear | 14 | 0 | 0 | 7.4 |
| ppstructure | 0.712 | -0.195 [-0.389, -0.018] | unclear | 14 | 15 | 0 | 214.6 |
| docstruct_paddle | 0.517 | +0.000 [+0.000, +0.000] | level | 14 | 0 | 0 | 2.6 |
| docstruct | 0.517 |  |  | 14 | 0 | 0 | 2.6 |
| unstructured | 0.439 | +0.078 [-0.252, +0.383] | unclear | 14 | 0 | 0 | 4.4 |
| docstruct_tesseract | 0.428 | +0.089 [-0.008, +0.216] | unclear | 14 | 0 | 0 | 2.3 |
| pymupdf4llm | 0.424 | +0.093 [-0.276, +0.474] | unclear | 14 | 0 | 0 | 10.1 |
| bare_paddle | 0.000 | +0.517 [+0.320, +0.713] | ahead | 14 | 0 | 0 | 4.0 |
| bare_tesseract | 0.000 | +0.517 [+0.320, +0.713] | ahead | 14 | 0 | 0 | 1.6 |

### ordered_pairs on scans_made

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docstruct_tesseract | 0.927 | -0.024 [-0.057, +0.012] | unclear | 95 | 0 | 0 | 2.4 |
| bare_tesseract | 0.904 | -0.001 [-0.044, +0.042] | unclear | 95 | 0 | 0 | 2.9 |
| docstruct_paddle | 0.903 | +0.000 [+0.000, +0.000] | level | 95 | 0 | 0 | 3.3 |
| docstruct | 0.903 |  |  | 95 | 0 | 0 | 3.3 |
| unstructured | 0.888 | +0.015 [-0.040, +0.071] | unclear | 95 | 0 | 0 | 5.5 |
| docling | 0.870 | +0.033 [-0.014, +0.076] | unclear | 95 | 0 | 0 | 4.3 |
| ppstructure | 0.734 | +0.167 [+0.081, +0.248] | ahead | 93 | 2 | 0 | 142.7 |
| pymupdf4llm | 0.627 | +0.276 [+0.182, +0.375] | ahead | 95 | 0 | 0 | 9.9 |
| bare_paddle | 0.605 | +0.298 [+0.221, +0.377] | ahead | 95 | 0 | 0 | 2.0 |

### headings on scans_made

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.880 | -0.219 [-0.348, -0.095] | behind | 58 | 0 | 0 | 4.3 |
| ppstructure | 0.843 | -0.182 [-0.319, -0.048] | behind | 58 | 2 | 0 | 142.7 |
| unstructured | 0.718 | -0.056 [-0.224, +0.117] | unclear | 58 | 0 | 0 | 5.5 |
| docstruct_tesseract | 0.672 | -0.011 [-0.083, +0.064] | unclear | 58 | 0 | 0 | 2.4 |
| docstruct_paddle | 0.661 | +0.000 [+0.000, +0.000] | level | 58 | 0 | 0 | 3.3 |
| docstruct | 0.661 |  |  | 58 | 0 | 0 | 3.3 |
| pymupdf4llm | 0.379 | +0.282 [+0.106, +0.456] | ahead | 58 | 0 | 0 | 9.9 |
| bare_paddle | 0.000 | +0.661 [+0.566, +0.755] | ahead | 58 | 0 | 0 | 2.0 |
| bare_tesseract | 0.000 | +0.661 [+0.566, +0.755] | ahead | 58 | 0 | 0 | 2.9 |

### no_leak on scans_made

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| ppstructure | 0.964 | -0.565 [-0.670, -0.454] | behind | 92 | 2 | 0 | 142.7 |
| docling | 0.956 | -0.545 [-0.658, -0.427] | behind | 94 | 0 | 0 | 4.3 |
| pymupdf4llm | 0.546 | -0.135 [-0.248, -0.021] | behind | 94 | 0 | 0 | 9.9 |
| docstruct_tesseract | 0.524 | -0.113 [-0.185, -0.046] | behind | 94 | 0 | 0 | 2.4 |
| unstructured | 0.522 | -0.111 [-0.248, +0.027] | unclear | 94 | 0 | 0 | 5.5 |
| docstruct_paddle | 0.411 | +0.000 [+0.000, +0.000] | level | 94 | 0 | 0 | 3.3 |
| docstruct | 0.411 |  |  | 94 | 0 | 0 | 3.3 |
| bare_tesseract | 0.114 | +0.296 [+0.205, +0.391] | ahead | 94 | 0 | 0 | 2.9 |
| bare_paddle | 0.064 | +0.347 [+0.263, +0.435] | ahead | 94 | 0 | 0 | 2.0 |

### captions on scans_made

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.737 | -0.116 [-0.265, +0.033] | unclear | 51 | 0 | 0 | 4.3 |
| docstruct_paddle | 0.621 | +0.000 [+0.000, +0.000] | level | 51 | 0 | 0 | 3.3 |
| docstruct | 0.621 |  |  | 51 | 0 | 0 | 3.3 |
| docstruct_tesseract | 0.590 | +0.031 [-0.043, +0.104] | unclear | 51 | 0 | 0 | 2.4 |
| ppstructure | 0.583 | +0.038 [-0.137, +0.201] | unclear | 51 | 2 | 0 | 142.7 |
| unstructured | 0.339 | +0.282 [+0.109, +0.458] | ahead | 51 | 0 | 0 | 5.5 |
| pymupdf4llm | 0.177 | +0.444 [+0.269, +0.608] | ahead | 51 | 0 | 0 | 9.9 |
| bare_paddle | 0.000 | +0.621 [+0.515, +0.725] | ahead | 51 | 0 | 0 | 2.0 |
| bare_tesseract | 0.000 | +0.621 [+0.515, +0.725] | ahead | 51 | 0 | 0 | 2.9 |

### teds on scans_made

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.776 | -0.209 [-0.363, -0.068] | behind | 31 | 0 | 0 | 4.3 |
| ppstructure | 0.725 | -0.159 [-0.310, -0.013] | unclear | 31 | 2 | 0 | 142.7 |
| unstructured | 0.571 | -0.004 [-0.205, +0.196] | unclear | 31 | 0 | 0 | 5.5 |
| docstruct_paddle | 0.567 | +0.000 [+0.000, +0.000] | level | 31 | 0 | 0 | 3.3 |
| docstruct | 0.567 |  |  | 31 | 0 | 0 | 3.3 |
| docstruct_tesseract | 0.527 | +0.040 [-0.048, +0.127] | unclear | 31 | 0 | 0 | 2.4 |
| pymupdf4llm | 0.330 | +0.237 [+0.015, +0.449] | unclear | 31 | 0 | 0 | 9.9 |
| bare_paddle | 0.000 | +0.567 [+0.439, +0.691] | ahead | 31 | 0 | 0 | 2.0 |
| bare_tesseract | 0.000 | +0.567 [+0.439, +0.691] | ahead | 31 | 0 | 0 | 2.9 |

### word_f1 on slides

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docstruct_paddle | 0.902 | +0.000 [+0.000, +0.000] | level | 45 | 0 | 0 | 0.8 |
| docstruct | 0.902 |  |  | 45 | 0 | 0 | 0.8 |
| bare_paddle | 0.902 | +0.000 [+0.000, +0.001] | level | 45 | 0 | 0 | 0.8 |
| docling | 0.890 | +0.012 [+0.003, +0.023] | unclear | 45 | 0 | 0 | 3.5 |
| pymupdf4llm | 0.889 | +0.013 [-0.003, +0.029] | unclear | 45 | 0 | 0 | 2.0 |
| docstruct_tesseract | 0.878 | +0.024 [-0.017, +0.075] | unclear | 45 | 0 | 0 | 1.0 |
| bare_tesseract | 0.857 | +0.045 [+0.010, +0.096] | unclear | 45 | 0 | 0 | 0.8 |
| unstructured | 0.851 | +0.052 [-0.025, +0.164] | unclear | 45 | 0 | 0 | 4.8 |
| ppstructure | 0.835 | +0.067 [+0.027, +0.115] | ahead | 45 | 0 | 0 | 52.3 |

### captions on slides

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| bare_paddle | 0.000 | +0.000 [+0.000, +0.000] | level | 2 | 0 | 0 | 0.8 |
| bare_tesseract | 0.000 | +0.000 [+0.000, +0.000] | level | 2 | 0 | 0 | 0.8 |
| docling | 0.000 | +0.000 [+0.000, +0.000] | level | 2 | 0 | 0 | 3.5 |
| docstruct_paddle | 0.000 | +0.000 [+0.000, +0.000] | level | 2 | 0 | 0 | 0.8 |
| docstruct_tesseract | 0.000 | +0.000 [+0.000, +0.000] | level | 2 | 0 | 0 | 1.0 |
| pymupdf4llm | 0.000 | +0.000 [+0.000, +0.000] | level | 2 | 0 | 0 | 2.0 |
| unstructured | 0.000 | +0.000 [+0.000, +0.000] | level | 2 | 0 | 0 | 4.8 |
| ppstructure | 0.000 | +0.000 [+0.000, +0.000] | level | 2 | 0 | 0 | 52.3 |
| docstruct | 0.000 |  |  | 2 | 0 | 0 | 0.8 |

### no_leak on slides

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| ppstructure | 0.733 | -0.695 [-0.956, -0.387] | behind | 17 | 0 | 0 | 52.3 |
| pymupdf4llm | 0.490 | -0.452 [-0.794, -0.180] | behind | 17 | 0 | 0 | 2.0 |
| unstructured | 0.437 | -0.399 [-0.762, -0.140] | behind | 17 | 0 | 0 | 4.8 |
| docling | 0.426 | -0.388 [-0.770, -0.123] | behind | 17 | 0 | 0 | 3.5 |
| docstruct_tesseract | 0.364 | -0.326 [-0.539, -0.138] | behind | 17 | 0 | 0 | 1.0 |
| bare_tesseract | 0.297 | -0.259 [-0.490, -0.078] | behind | 17 | 0 | 0 | 0.8 |
| docstruct_paddle | 0.038 | +0.000 [+0.000, +0.000] | level | 17 | 0 | 0 | 0.8 |
| docstruct | 0.038 |  |  | 17 | 0 | 0 | 0.8 |
| bare_paddle | 0.029 | +0.008 [+0.000, +0.029] | unclear | 17 | 0 | 0 | 0.8 |

### teds on slides

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 1.000 | +0.000 [+0.000, +0.000] | level | 3 | 0 | 0 | 3.5 |
| docstruct_paddle | 1.000 | +0.000 [+0.000, +0.000] | level | 3 | 0 | 0 | 0.8 |
| ppstructure | 1.000 | +0.000 [+0.000, +0.000] | level | 3 | 0 | 0 | 52.3 |
| docstruct | 1.000 |  |  | 3 | 0 | 0 | 0.8 |
| docstruct_tesseract | 0.966 | +0.033 [+0.000, +0.050] | unclear | 3 | 0 | 0 | 1.0 |
| unstructured | 0.705 | +0.295 [+0.192, +0.500] | ahead | 3 | 0 | 0 | 4.8 |
| pymupdf4llm | 0.666 | +0.333 [+0.000, +1.000] | unclear | 3 | 0 | 0 | 2.0 |
| bare_paddle | 0.000 | +1.000 [+1.000, +1.000] | ahead | 3 | 0 | 0 | 0.8 |
| bare_tesseract | 0.000 | +1.000 [+1.000, +1.000] | ahead | 3 | 0 | 0 | 0.8 |

### merged_cells on tables_crops

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.587 | -0.587 [-0.720, -0.444] | behind | 70 | 0 | 0 | 4.3 |
| ppstructure | 0.204 | -0.204 [-0.304, -0.114] | behind | 70 | 0 | 0 | 29.1 |
| unstructured | 0.017 | -0.017 [-0.047, +0.000] | unclear | 70 | 0 | 0 | 3.7 |
| bare_paddle | 0.000 | +0.000 [+0.000, +0.000] | level | 70 | 0 | 0 | 1.1 |
| bare_tesseract | 0.000 | +0.000 [+0.000, +0.000] | level | 70 | 0 | 0 | 0.5 |
| docstruct_paddle | 0.000 | +0.000 [+0.000, +0.000] | level | 70 | 0 | 0 | 1.5 |
| docstruct_tesseract | 0.000 | +0.000 [+0.000, +0.000] | level | 70 | 0 | 0 | 0.6 |
| pymupdf4llm | 0.000 | +0.000 [+0.000, +0.000] | level | 70 | 0 | 0 | 2.4 |
| docstruct | 0.000 |  |  | 70 | 0 | 0 | 1.5 |

### found on tables_crops

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.981 | -0.094 [-0.156, -0.038] | behind | 160 | 0 | 0 | 4.3 |
| ppstructure | 0.925 | -0.037 [-0.105, +0.025] | unclear | 160 | 0 | 0 | 29.1 |
| docstruct_paddle | 0.887 | +0.000 [+0.000, +0.000] | level | 160 | 0 | 0 | 1.5 |
| docstruct | 0.887 |  |  | 160 | 0 | 0 | 1.5 |
| docstruct_tesseract | 0.856 | +0.031 [-0.019, +0.082] | unclear | 160 | 0 | 0 | 0.6 |
| unstructured | 0.850 | +0.037 [-0.037, +0.113] | unclear | 160 | 0 | 0 | 3.7 |
| pymupdf4llm | 0.681 | +0.206 [+0.097, +0.312] | ahead | 160 | 0 | 0 | 2.4 |
| bare_paddle | 0.000 | +0.887 [+0.836, +0.932] | ahead | 160 | 0 | 0 | 1.1 |
| bare_tesseract | 0.000 | +0.887 [+0.836, +0.932] | ahead | 160 | 0 | 0 | 0.5 |

### word_f1 on tables_crops

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docstruct_paddle | 0.918 | +0.000 [+0.000, +0.000] | level | 160 | 0 | 0 | 1.5 |
| docstruct | 0.918 |  |  | 160 | 0 | 0 | 1.5 |
| bare_paddle | 0.916 | +0.002 [-0.000, +0.004] | level | 160 | 0 | 0 | 1.1 |
| docling | 0.871 | +0.047 [+0.029, +0.065] | ahead | 160 | 0 | 0 | 4.3 |
| ppstructure | 0.808 | +0.110 [+0.079, +0.144] | ahead | 160 | 0 | 0 | 29.1 |
| pymupdf4llm | 0.722 | +0.196 [+0.155, +0.239] | ahead | 160 | 0 | 0 | 2.4 |
| bare_tesseract | 0.699 | +0.219 [+0.188, +0.252] | ahead | 160 | 0 | 0 | 0.5 |
| docstruct_tesseract | 0.697 | +0.221 [+0.191, +0.254] | ahead | 160 | 0 | 0 | 0.6 |
| unstructured | 0.693 | +0.225 [+0.186, +0.266] | ahead | 160 | 0 | 0 | 3.7 |

### found on tables_real

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.931 | -0.069 [-0.131, -0.006] | unclear | 160 | 0 | 0 | 7.1 |
| ppstructure | 0.931 | -0.069 [-0.145, +0.000] | unclear | 159 | 1 | 0 | 115.2 |
| unstructured | 0.912 | -0.050 [-0.128, +0.025] | unclear | 160 | 0 | 0 | 4.9 |
| pymupdf4llm | 0.881 | -0.019 [-0.100, +0.062] | unclear | 160 | 0 | 0 | 0.8 |
| docstruct_paddle | 0.863 | +0.000 [+0.000, +0.000] | level | 160 | 0 | 0 | 0.1 |
| docstruct | 0.863 |  |  | 160 | 0 | 0 | 0.1 |
| docstruct_tesseract | 0.856 | +0.006 [+0.000, +0.019] | level | 160 | 0 | 0 | 0.1 |
| bare_paddle | 0.000 | +0.863 [+0.806, +0.912] | ahead | 160 | 0 | 0 | 0.0 |
| bare_tesseract | 0.000 | +0.863 [+0.806, +0.912] | ahead | 160 | 0 | 0 | 0.0 |

### paragraph_in_chunk on figures

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docstruct_paddle | 0.975 | +0.000 [+0.000, +0.000] | level | 103 | 0 | 0 | 0.2 |
| docstruct_tesseract | 0.975 | +0.000 [+0.000, +0.000] | level | 103 | 0 | 0 | 0.1 |
| docstruct | 0.975 |  |  | 103 | 0 | 0 | 0.2 |
| pymupdf4llm | 0.956 | +0.019 [-0.020, +0.069] | unclear | 103 | 0 | 0 | 0.5 |
| docling | 0.939 | +0.037 [-0.013, +0.094] | unclear | 103 | 0 | 0 | 2.4 |
| unstructured | 0.801 | +0.174 [+0.104, +0.259] | ahead | 103 | 0 | 0 | 2.8 |
| bare_paddle |  |  |  | 0 | 0 | 0 | 0.0 |
| bare_tesseract |  |  |  | 0 | 0 | 0 | 0.0 |
| ppstructure |  |  |  | 0 | 0 | 0 | 95.9 |

### chunk_words on figures

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docstruct_paddle | 178.721 | +0.000 [+0.000, +0.000] |  | 120 | 0 | 0 | 0.2 |
| docstruct | 178.721 |  |  | 120 | 0 | 0 | 0.2 |
| docstruct_tesseract | 177.649 | +1.072 [-0.157, +2.901] |  | 120 | 0 | 0 | 0.1 |
| pymupdf4llm | 130.301 | +48.420 [+21.691, +73.605] |  | 120 | 0 | 0 | 0.5 |
| docling | 109.894 | +68.827 [+47.230, +92.818] |  | 120 | 0 | 0 | 2.4 |
| unstructured | 59.292 | +119.429 [+94.496, +144.861] |  | 120 | 0 | 0 | 2.8 |
| bare_paddle |  |  |  | 0 | 0 | 0 | 0.0 |
| bare_tesseract |  |  |  | 0 | 0 | 0 | 0.0 |
| ppstructure |  |  |  | 0 | 0 | 0 | 95.9 |

### pair_in_chunk on forms

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docstruct_paddle | 0.766 | +0.000 [+0.000, +0.000] | level | 117 | 0 | 0 | 2.8 |
| docstruct | 0.766 |  |  | 117 | 0 | 0 | 2.8 |
| docling | 0.765 | +0.001 [-0.034, +0.037] | unclear | 117 | 0 | 0 | 3.1 |
| docstruct_tesseract | 0.572 | +0.194 [+0.164, +0.224] | ahead | 117 | 0 | 0 | 1.1 |
| unstructured | 0.450 | +0.316 [+0.269, +0.364] | ahead | 117 | 0 | 0 | 5.1 |
| pymupdf4llm | 0.211 | +0.555 [+0.484, +0.624] | ahead | 117 | 0 | 0 | 4.5 |
| bare_paddle |  |  |  | 0 | 0 | 0 | 2.8 |
| bare_tesseract |  |  |  | 0 | 0 | 0 | 1.2 |
| ppstructure |  |  |  | 0 | 0 | 0 | 75.3 |

### words_with_caption on made_charts

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docstruct_paddle | 0.875 | +0.000 [+0.000, +0.000] | level | 24 | 0 | 0 | 0.0 |
| unstructured | 0.875 | +0.000 [+0.000, +0.000] | level | 24 | 0 | 0 | 2.2 |
| docstruct | 0.875 |  |  | 24 | 0 | 0 | 0.0 |
| pymupdf4llm | 0.010 | +0.865 [+0.844, +0.875] | ahead | 24 | 0 | 0 | 0.3 |
| docling | 0.000 | +0.875 [+0.875, +0.875] | ahead | 24 | 0 | 0 | 1.5 |
| bare_paddle |  |  |  | 0 | 0 | 0 | 0.0 |
| ppstructure |  |  |  | 0 | 0 | 0 | 33.7 |

### value_after_label on made_forms

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docstruct_paddle | 1.000 | +0.000 [+0.000, +0.000] | level | 24 | 0 | 0 | 0.0 |
| pymupdf4llm | 1.000 | +0.000 [+0.000, +0.000] | level | 24 | 0 | 0 | 0.3 |
| ppstructure | 1.000 | +0.000 [+0.000, +0.000] | level | 24 | 0 | 0 | 33.2 |
| docstruct | 1.000 |  |  | 24 | 0 | 0 | 0.0 |
| docling | 0.000 | +1.000 [+1.000, +1.000] | ahead | 24 | 0 | 0 | 1.3 |
| unstructured | 0.000 | +1.000 [+1.000, +1.000] | ahead | 24 | 0 | 0 | 2.0 |

### ticks_told_apart on made_forms

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docstruct_paddle | 1.000 | +0.000 [+0.000, +0.000] | level | 24 | 0 | 0 | 0.0 |
| docstruct | 1.000 |  |  | 24 | 0 | 0 | 0.0 |
| pymupdf4llm | 0.542 | +0.458 [+0.208, +0.708] | ahead | 24 | 0 | 0 | 0.3 |
| docling | 0.083 | +0.917 [+0.750, +1.000] | ahead | 24 | 0 | 0 | 1.3 |
| unstructured | 0.000 | +1.000 [+1.000, +1.000] | ahead | 24 | 0 | 0 | 2.0 |
| ppstructure | 0.000 | +1.000 [+1.000, +1.000] | ahead | 24 | 0 | 0 | 33.2 |

### warning_with_step on made_manuals

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 1.000 | +0.000 [+0.000, +0.000] | level | 24 | 0 | 0 | 1.3 |
| docstruct_paddle | 1.000 | +0.000 [+0.000, +0.000] | level | 24 | 0 | 0 | 0.1 |
| pymupdf4llm | 1.000 | +0.000 [+0.000, +0.000] | level | 24 | 0 | 0 | 0.6 |
| unstructured | 1.000 | +0.000 [+0.000, +0.000] | level | 24 | 0 | 0 | 6.6 |
| docstruct | 1.000 |  |  | 24 | 0 | 0 | 0.1 |
| ppstructure |  |  |  | 0 | 0 | 0 | 173.4 |

### slide_is_chunk on made_slides

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 1.000 | +0.000 [+0.000, +0.000] | level | 24 | 0 | 0 | 10.8 |
| docstruct_paddle | 1.000 | +0.000 [+0.000, +0.000] | level | 24 | 0 | 0 | 0.0 |
| pymupdf4llm | 1.000 | +0.000 [+0.000, +0.000] | level | 24 | 0 | 0 | 2.2 |
| docstruct | 1.000 |  |  | 24 | 0 | 0 | 0.0 |
| unstructured | 0.339 | +0.661 [+0.568, +0.750] | ahead | 24 | 0 | 0 | 19.5 |
| ppstructure |  |  |  | 0 | 0 | 0 | 332.2 |

### one_table on made_tables

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docstruct_paddle | 0.904 | +0.000 [+0.000, +0.000] | level | 24 | 0 | 0 | 0.2 |
| docstruct | 0.904 |  |  | 24 | 0 | 0 | 0.2 |
| pymupdf4llm | 0.447 | +0.457 [+0.347, +0.550] | ahead | 24 | 0 | 0 | 2.1 |
| ppstructure | 0.440 | +0.464 [+0.355, +0.557] | ahead | 24 | 0 | 0 | 272.1 |
| unstructured | 0.366 | +0.538 [+0.434, +0.626] | ahead | 24 | 0 | 0 | 10.6 |
| docling | 0.239 | +0.665 [+0.556, +0.776] | ahead | 24 | 0 | 0 | 8.2 |

### row_with_head on made_tables

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docstruct_paddle | 0.859 | +0.000 [+0.000, +0.000] | level | 24 | 0 | 0 | 0.2 |
| docstruct | 0.859 |  |  | 24 | 0 | 0 | 0.2 |
| pymupdf4llm | 0.734 | +0.125 [+0.033, +0.242] | ahead | 24 | 0 | 0 | 2.1 |
| unstructured | 0.559 | +0.300 [+0.189, +0.435] | ahead | 24 | 0 | 0 | 10.6 |
| docling | 0.110 | +0.749 [+0.604, +0.884] | ahead | 24 | 0 | 0 | 8.2 |
| ppstructure |  |  |  | 0 | 0 | 0 | 272.1 |

### paragraph_in_chunk on magazines

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docstruct_paddle | 0.953 | +0.000 [+0.000, +0.000] | level | 56 | 0 | 0 | 5.3 |
| docstruct | 0.953 |  |  | 56 | 0 | 0 | 5.3 |
| docling | 0.934 | +0.018 [-0.015, +0.077] | unclear | 56 | 0 | 0 | 8.3 |
| docstruct_tesseract | 0.929 | +0.023 [-0.007, +0.063] | unclear | 56 | 0 | 0 | 3.1 |
| unstructured | 0.844 | +0.109 [+0.027, +0.181] | ahead | 56 | 0 | 0 | 8.3 |
| pymupdf4llm | 0.765 | +0.187 [+0.079, +0.315] | ahead | 56 | 0 | 0 | 10.2 |
| bare_paddle |  |  |  | 0 | 0 | 0 | 5.1 |
| bare_tesseract |  |  |  | 0 | 0 | 0 | 2.1 |
| ppstructure |  |  |  | 0 | 0 | 0 | 101.3 |

### chunk_words on magazines

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docstruct_paddle | 265.631 | +0.000 [+0.000, +0.000] |  | 60 | 0 | 0 | 5.3 |
| docstruct | 265.631 |  |  | 60 | 0 | 0 | 5.3 |
| docstruct_tesseract | 259.683 | +5.948 [-16.583, +24.235] |  | 60 | 0 | 0 | 3.1 |
| pymupdf4llm | 134.940 | +129.942 [+48.955, +197.282] |  | 56 | 0 | 0 | 10.2 |
| docling | 106.267 | +161.358 [+102.456, +219.201] |  | 59 | 0 | 0 | 8.3 |
| unstructured | 58.154 | +207.477 [+137.706, +273.561] |  | 60 | 0 | 0 | 8.3 |
| bare_paddle |  |  |  | 0 | 0 | 0 | 5.1 |
| bare_tesseract |  |  |  | 0 | 0 | 0 | 2.1 |
| ppstructure |  |  |  | 0 | 0 | 0 | 101.3 |

### chunk_words on manuals

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docstruct_paddle | 223.165 | +0.000 [+0.000, +0.000] |  | 102 | 0 | 0 | 0.1 |
| docstruct | 223.165 |  |  | 102 | 0 | 0 | 0.1 |
| docstruct_tesseract | 221.146 | +2.019 [-0.729, +7.099] |  | 102 | 0 | 0 | 0.1 |
| pymupdf4llm | 107.494 | +115.671 [+91.213, +139.037] |  | 102 | 0 | 0 | 0.4 |
| docling | 90.826 | +132.339 [+108.329, +158.859] |  | 102 | 0 | 0 | 0.8 |
| unstructured | 55.973 | +167.192 [+140.714, +195.724] |  | 102 | 0 | 0 | 4.4 |
| bare_paddle |  |  |  | 0 | 0 | 0 | 0.0 |
| bare_tesseract |  |  |  | 0 | 0 | 0 | 0.0 |
| ppstructure |  |  |  | 0 | 0 | 0 | 58.1 |

### paragraph_in_chunk on mixed

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docstruct_tesseract | 0.981 | -0.008 [-0.019, +0.002] | level | 78 | 0 | 0 | 2.3 |
| docstruct_paddle | 0.973 | +0.000 [+0.000, +0.000] | level | 78 | 0 | 0 | 2.6 |
| docstruct | 0.973 |  |  | 78 | 0 | 0 | 2.6 |
| pymupdf4llm | 0.910 | +0.063 [+0.011, +0.130] | unclear | 78 | 0 | 0 | 10.1 |
| docling | 0.907 | +0.067 [+0.016, +0.128] | unclear | 78 | 0 | 0 | 7.4 |
| unstructured | 0.813 | +0.161 [+0.091, +0.237] | ahead | 78 | 0 | 0 | 4.4 |
| bare_paddle |  |  |  | 0 | 0 | 0 | 4.0 |
| bare_tesseract |  |  |  | 0 | 0 | 0 | 1.6 |
| ppstructure |  |  |  | 0 | 15 | 0 | 214.6 |

### chunk_words on mixed

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docstruct_paddle | 306.442 | +0.000 [+0.000, +0.000] |  | 87 | 0 | 0 | 2.6 |
| docstruct | 306.442 |  |  | 87 | 0 | 0 | 2.6 |
| docstruct_tesseract | 251.318 | +55.124 [+24.416, +88.847] |  | 87 | 0 | 0 | 2.3 |
| pymupdf4llm | 159.261 | +147.181 [+92.661, +203.263] |  | 87 | 0 | 0 | 10.1 |
| docling | 107.828 | +198.614 [+153.260, +249.556] |  | 87 | 0 | 0 | 7.4 |
| unstructured | 65.785 | +240.657 [+195.727, +290.561] |  | 87 | 0 | 0 | 4.4 |
| bare_paddle |  |  |  | 0 | 0 | 0 | 4.0 |
| bare_tesseract |  |  |  | 0 | 0 | 0 | 1.6 |
| ppstructure |  |  |  | 0 | 15 | 0 | 214.6 |

### paragraph_in_chunk on scans_made

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docstruct_tesseract | 0.992 | -0.009 [-0.036, +0.007] | unclear | 85 | 0 | 0 | 2.4 |
| docstruct_paddle | 0.983 | +0.000 [+0.000, +0.000] | level | 85 | 0 | 0 | 3.3 |
| docstruct | 0.983 |  |  | 85 | 0 | 0 | 3.3 |
| docling | 0.940 | +0.043 [+0.019, +0.072] | unclear | 85 | 0 | 0 | 4.3 |
| unstructured | 0.839 | +0.144 [+0.077, +0.206] | ahead | 85 | 0 | 0 | 5.5 |
| pymupdf4llm | 0.654 | +0.328 [+0.226, +0.440] | ahead | 85 | 0 | 0 | 9.9 |
| bare_paddle |  |  |  | 0 | 0 | 0 | 2.0 |
| bare_tesseract |  |  |  | 0 | 0 | 0 | 2.9 |
| ppstructure |  |  |  | 0 | 2 | 0 | 142.7 |

### chunk_words on scans_made

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docstruct_paddle | 246.527 | +0.000 [+0.000, +0.000] |  | 100 | 0 | 0 | 3.3 |
| docstruct | 246.527 |  |  | 100 | 0 | 0 | 3.3 |
| docstruct_tesseract | 216.486 | +30.042 [+15.791, +45.189] |  | 100 | 0 | 0 | 2.4 |
| pymupdf4llm | 150.885 | +95.490 [+60.276, +135.046] |  | 98 | 0 | 0 | 9.9 |
| docling | 105.102 | +141.425 [+110.754, +175.345] |  | 100 | 0 | 0 | 4.3 |
| unstructured | 61.254 | +185.273 [+155.646, +218.716] |  | 100 | 0 | 0 | 5.5 |
| bare_paddle |  |  |  | 0 | 0 | 0 | 2.0 |
| bare_tesseract |  |  |  | 0 | 0 | 0 | 2.9 |
| ppstructure |  |  |  | 0 | 2 | 0 | 142.7 |

### paragraph_in_chunk on slides

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.963 | +0.000 [+0.000, +0.000] | level | 27 | 0 | 0 | 3.5 |
| docstruct_paddle | 0.963 | +0.000 [+0.000, +0.000] | level | 27 | 0 | 0 | 0.8 |
| docstruct | 0.963 |  |  | 27 | 0 | 0 | 0.8 |
| docstruct_tesseract | 0.926 | +0.037 [+0.000, +0.130] | unclear | 27 | 0 | 0 | 1.0 |
| pymupdf4llm | 0.926 | +0.037 [+0.000, +0.160] | unclear | 27 | 0 | 0 | 2.0 |
| unstructured | 0.685 | +0.278 [+0.107, +0.500] | ahead | 27 | 0 | 0 | 4.8 |
| bare_paddle |  |  |  | 0 | 0 | 0 | 0.8 |
| bare_tesseract |  |  |  | 0 | 0 | 0 | 0.8 |
| ppstructure |  |  |  | 0 | 0 | 0 | 52.3 |

### chunk_words on slides

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docstruct_paddle | 59.744 | +0.000 [+0.000, +0.000] |  | 52 | 0 | 0 | 0.8 |
| docstruct | 59.744 |  |  | 52 | 0 | 0 | 0.8 |
| docstruct_tesseract | 55.451 | +5.229 [+1.254, +9.625] |  | 51 | 0 | 0 | 1.0 |
| pymupdf4llm | 54.673 | +5.071 [-1.988, +13.701] |  | 52 | 0 | 0 | 2.0 |
| docling | 49.686 | +11.150 [+3.567, +18.968] |  | 51 | 0 | 0 | 3.5 |
| unstructured | 38.440 | +22.240 [+10.754, +36.031] |  | 51 | 0 | 0 | 4.8 |
| bare_paddle |  |  |  | 0 | 0 | 0 | 0.8 |
| bare_tesseract |  |  |  | 0 | 0 | 0 | 0.8 |
| ppstructure |  |  |  | 0 | 0 | 0 | 52.3 |

### Characters right, by language

| language | bare_paddle | bare_tesseract | docling_tesseract | docstruct | docstruct_paddle | docstruct_tesseract | easyocr | ppstructure | pymupdf4llm | unstructured |
|---|---|---|---|---|---|---|---|---|---|---|
| Assamese | - | 0.875 | 0.864 | 0.848 | - | 0.848 | 0.808 | - | 0.763 | 0.836 |
| Bengali | - | 0.848 | 0.803 | 0.690 | - | 0.690 | 0.783 | - | 0.729 | 0.800 |
| English | 0.977 | 0.697 | 0.779 | 0.996 | 0.996 | 0.660 | 0.870 | 0.928 | 0.732 | 0.771 |
| Gujarati | - | 0.791 | 0.720 | 0.718 | - | 0.718 | - | - | 0.713 | 0.745 |
| Hindi | 0.466 | 0.826 | 0.841 | 0.727 | 0.446 | 0.727 | 0.829 | 0.702 | 0.805 | 0.791 |
| Kannada | - | 0.815 | 0.853 | 0.771 | - | 0.771 | 0.795 | - | 0.759 | 0.795 |
| Malayalam | - | 0.818 | 0.833 | 0.715 | - | 0.715 | - | - | 0.746 | 0.816 |
| Marathi | 0.454 | 0.703 | 0.655 | 0.655 | 0.429 | 0.655 | 0.827 | 0.609 | 0.540 | 0.718 |
| Nepali | 0.336 | 0.985 | 0.985 | 0.969 | 0.312 | 0.969 | 0.914 | 0.599 | 0.972 | 0.952 |
| Odia | - | 0.728 | 0.305 | 0.614 | - | 0.614 | - | - | 0.663 | 0.696 |
| Punjabi | - | 0.724 | 0.707 | 0.672 | - | 0.672 | - | - | 0.589 | 0.663 |
| Sanskrit | 0.342 | 0.451 | 0.521 | 0.243 | 0.344 | 0.243 | - | 0.527 | 0.242 | 0.591 |
| Tamil | 0.792 | 0.747 | 0.723 | 0.800 | 0.800 | 0.701 | - | 0.794 | 0.729 | 0.730 |
| Telugu | 0.749 | 0.823 | 0.839 | 0.749 | 0.749 | 0.704 | 0.808 | 0.698 | 0.648 | 0.811 |
| Urdu | - | 0.230 | 0.287 | 0.161 | - | 0.161 | 0.647 | 0.088 | 0.203 | 0.215 |
