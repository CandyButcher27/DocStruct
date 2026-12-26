# DocStruct against other tools, by kind of document

2026-12-26, DocStruct at f1a2bcf (main, not released), `scripts/compare.py`. Rules and limits: `notes.md`, Stages 51 and 59.
Rows of the other tools are from 2026-12-25 (Stage 51), those of `tables_crops` from the rerun with corrected gold (Stage
54), MinerU from 2026-12-26. DocStruct was scored on these pages several times during the work, to report and to compare versions. 82 of the 102
pages of manuals come from documents of which other pages were used for tuning.
`docstruct` is DocStruct with PaddleOCR; for Indian languages, with PaddleOCR for English, Tamil and
Telugu and Tesseract for the rest. The `bare_` rows are the OCR engines or the text of the PDF alone.
Verdicts for `docstruct_` and `bare_` rows are not corrected for the number of tools. Suites named
`made_` hold PDFs that we generated; they decide nothing. Seconds per page of `ppstructure` come from
two kinds of machines, those of `mineru` from a GPU, all others from CPUs: do not compare them.

Versions: docling 2.159.2, unstructured 0.27.40 (unstructured-inference 1.6.19), paddleocr 3.8.0 with
paddlex 3.8.0 and paddlepaddle 3.3.1, pymupdf4llm 2.3, easyocr 1.7.2, rapidocr 3.10.1, mineru 2.7.6 (pipeline backend).

## Verdict for DocStruct against each tool

| kind | docling | docling_tesseract | unstructured | ppstructure | pymupdf4llm | easyocr | mineru | guard |
|---|---|---|---|---|---|---|---|---|
| 1 Scanned PDFs | unclear | - | ahead | unclear | ahead | - | unclear | docling: unclear, unstructured: unclear, ppstructure: ahead, pymupdf4llm: ahead, mineru: unclear |
| 2 Complex tables | behind | - | ahead | unclear | ahead | - | unclear | docling: behind, unstructured: ahead, ppstructure: unclear, pymupdf4llm: unclear, mineru: unclear |
| 3 Technical manuals | behind | - | unclear | unclear | behind | - | behind | docling: unclear, unstructured: ahead, pymupdf4llm: unclear |
| 4 Forms | ahead | - | ahead | unclear | ahead | - | ahead | docling: unclear, unstructured: ahead, ppstructure: ahead, pymupdf4llm: ahead, mineru: ahead |
| 5 Reports with figures | unclear | - | unclear | unclear | unclear | - | ahead | docling: unclear, unstructured: unclear, ppstructure: ahead, pymupdf4llm: unclear, mineru: ahead |
| 6 Magazines, newspapers | behind | - | unclear | unclear | ahead | - | unclear | docling: behind, unstructured: unclear, ppstructure: behind, pymupdf4llm: unclear, mineru: behind |
| 7 Presentations | unclear | - | unclear | unclear | ahead | - | unclear | docling: unclear, unstructured: unclear, ppstructure: unclear, pymupdf4llm: unclear, mineru: unclear |
| 8 Mixed content | unclear | - | unclear | ahead | unclear | - | ahead | docling: unclear, unstructured: unclear, ppstructure: unclear, pymupdf4llm: unclear, mineru: ahead |
| Indian languages | - | unclear | unclear | ahead | ahead | unclear | - | docling_tesseract: unclear, unstructured: unclear, ppstructure: ahead, pymupdf4llm: ahead, easyocr: ahead |

### 1 Scanned PDFs: passage_read on scans_real (decides)

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.741 | -0.030 [-0.056, -0.008] | unclear | 98 | 0 | 0 | 5.0 |
| bare_paddle | 0.711 | -0.000 [-0.013, +0.012] | level | 98 | 0 | 0 | 2.1 |
| docstruct_paddle | 0.711 | +0.000 [+0.000, +0.000] | level | 98 | 0 | 0 | 3.6 |
| docstruct | 0.711 |  |  | 98 | 0 | 0 | 3.6 |
| mineru | 0.684 | +0.026 [-0.010, +0.065] | unclear | 98 | 0 | 0 | 3.0 |
| ppstructure | 0.663 | +0.049 [+0.002, +0.101] | unclear | 97 | 1 | 0 | 138.4 |
| pymupdf4llm | 0.564 | +0.146 [+0.117, +0.178] | ahead | 98 | 0 | 0 | 10.1 |
| bare_tesseract | 0.462 | +0.249 [+0.195, +0.306] | ahead | 98 | 0 | 0 | 4.3 |
| unstructured | 0.459 | +0.252 [+0.180, +0.328] | ahead | 98 | 0 | 0 | 10.4 |

### 1 Scanned PDFs: word_f1 on scans_made (guard)

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| bare_paddle | 0.914 | -0.013 [-0.040, +0.005] | unclear | 67 | 0 | 0 | 2.0 |
| docling | 0.911 | -0.010 [-0.051, +0.020] | unclear | 67 | 0 | 0 | 4.3 |
| docstruct_paddle | 0.901 | +0.000 [+0.000, +0.000] | level | 67 | 0 | 0 | 4.1 |
| docstruct | 0.901 |  |  | 67 | 0 | 0 | 4.1 |
| bare_tesseract | 0.883 | +0.018 [+0.003, +0.036] | unclear | 67 | 0 | 0 | 2.9 |
| mineru | 0.869 | +0.031 [-0.024, +0.085] | unclear | 67 | 0 | 0 | 6.1 |
| unstructured | 0.863 | +0.038 [+0.004, +0.092] | unclear | 67 | 0 | 0 | 5.5 |
| ppstructure | 0.818 | +0.086 [+0.033, +0.135] | ahead | 66 | 2 | 0 | 142.7 |
| pymupdf4llm | 0.735 | +0.166 [+0.108, +0.233] | ahead | 67 | 0 | 0 | 9.9 |

### 2 Complex tables: teds on tables_crops (decides)

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.902 | -0.144 [-0.207, -0.088] | behind | 160 | 0 | 0 | 5.7 |
| docstruct_paddle | 0.759 | +0.000 [+0.000, +0.000] | level | 160 | 0 | 0 | 1.7 |
| docstruct | 0.759 |  |  | 160 | 0 | 0 | 1.7 |
| ppstructure | 0.689 | +0.069 [-0.007, +0.145] | unclear | 160 | 0 | 0 | 32.7 |
| mineru | 0.681 | +0.078 [-0.013, +0.168] | unclear | 160 | 0 | 0 | 3.2 |
| pymupdf4llm | 0.433 | +0.326 [+0.234, +0.415] | ahead | 160 | 0 | 0 | 1.5 |
| unstructured | 0.388 | +0.371 [+0.300, +0.440] | ahead | 160 | 0 | 0 | 2.9 |

### 2 Complex tables: cell_tests on tables_real (guard)

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.782 | -0.128 [-0.206, -0.055] | behind | 160 | 0 | 0 | 7.1 |
| mineru | 0.749 | -0.095 [-0.179, -0.010] | unclear | 160 | 0 | 0 | 4.5 |
| ppstructure | 0.723 | -0.071 [-0.170, +0.026] | unclear | 159 | 1 | 0 | 115.2 |
| pymupdf4llm | 0.681 | -0.026 [-0.122, +0.066] | unclear | 160 | 0 | 0 | 0.8 |
| docstruct_paddle | 0.655 | +0.000 [+0.000, +0.000] | level | 160 | 0 | 0 | 0.1 |
| docstruct | 0.655 |  |  | 160 | 0 | 0 | 0.1 |
| unstructured | 0.428 | +0.227 [+0.122, +0.330] | ahead | 160 | 0 | 0 | 4.9 |
| bare_paddle | 0.000 | +0.655 [+0.592, +0.718] | ahead | 160 | 0 | 0 | 0.0 |
| bare_tesseract | 0.000 | +0.655 [+0.592, +0.718] | ahead | 160 | 0 | 0 | 0.0 |

### 3 Technical manuals: headings on manuals (decides)

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.890 | -0.147 [-0.219, -0.067] | behind | 102 | 0 | 0 | 0.8 |
| pymupdf4llm | 0.862 | -0.120 [-0.194, -0.047] | behind | 102 | 0 | 0 | 0.4 |
| mineru | 0.848 | -0.105 [-0.184, -0.022] | behind | 102 | 0 | 0 | 2.6 |
| ppstructure | 0.792 | -0.049 [-0.133, +0.040] | unclear | 102 | 0 | 0 | 58.1 |
| unstructured | 0.790 | -0.047 [-0.115, +0.040] | unclear | 102 | 0 | 0 | 4.4 |
| docstruct_paddle | 0.742 | +0.000 [+0.000, +0.000] | level | 102 | 0 | 0 | 0.1 |
| docstruct | 0.742 |  |  | 102 | 0 | 0 | 0.1 |
| bare_paddle | 0.000 | +0.742 [+0.671, +0.805] | ahead | 102 | 0 | 0 | 0.0 |
| bare_tesseract | 0.000 | +0.742 [+0.671, +0.805] | ahead | 102 | 0 | 0 | 0.0 |

### 3 Technical manuals: paragraph_in_chunk on manuals (guard)

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docstruct_paddle | 0.996 | +0.000 [+0.000, +0.000] | level | 94 | 0 | 0 | 0.1 |
| docstruct | 0.996 |  |  | 94 | 0 | 0 | 0.1 |
| pymupdf4llm | 0.983 | +0.013 [-0.007, +0.051] | unclear | 94 | 0 | 0 | 0.4 |
| docling | 0.967 | +0.028 [-0.003, +0.073] | unclear | 94 | 0 | 0 | 0.8 |
| unstructured | 0.918 | +0.077 [+0.037, +0.128] | ahead | 94 | 0 | 0 | 4.4 |
| bare_paddle |  |  |  | 0 | 0 | 0 | 0.0 |
| bare_tesseract |  |  |  | 0 | 0 | 0 | 0.0 |
| ppstructure |  |  |  | 0 | 0 | 0 | 58.1 |
| mineru |  |  |  | 0 | 0 | 0 | 2.6 |

### 4 Forms: answer_after_question on forms (decides)

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docstruct_paddle | 0.613 | +0.000 [+0.000, +0.000] | level | 117 | 0 | 0 | 2.1 |
| docstruct | 0.613 |  |  | 117 | 0 | 0 | 2.1 |
| ppstructure | 0.555 | +0.058 [+0.013, +0.107] | unclear | 117 | 0 | 0 | 75.3 |
| docling | 0.542 | +0.071 [+0.024, +0.121] | ahead | 117 | 0 | 0 | 3.1 |
| bare_tesseract | 0.541 | +0.072 [+0.040, +0.108] | ahead | 117 | 0 | 0 | 1.2 |
| mineru | 0.522 | +0.091 [+0.037, +0.147] | ahead | 117 | 0 | 0 | 2.9 |
| unstructured | 0.460 | +0.153 [+0.110, +0.197] | ahead | 117 | 0 | 0 | 5.1 |
| pymupdf4llm | 0.456 | +0.157 [+0.115, +0.201] | ahead | 117 | 0 | 0 | 4.5 |
| bare_paddle | 0.393 | +0.220 [+0.181, +0.259] | ahead | 117 | 0 | 0 | 2.8 |

### 4 Forms: word_f1 on forms (guard)

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| bare_paddle | 0.913 | -0.006 [-0.011, +0.000] | level | 119 | 0 | 0 | 2.8 |
| docstruct_paddle | 0.907 | +0.000 [+0.000, +0.000] | level | 119 | 0 | 0 | 2.1 |
| docstruct | 0.907 |  |  | 119 | 0 | 0 | 2.1 |
| docling | 0.894 | +0.013 [-0.002, +0.029] | unclear | 119 | 0 | 0 | 3.1 |
| bare_tesseract | 0.857 | +0.051 [+0.040, +0.062] | ahead | 119 | 0 | 0 | 1.2 |
| pymupdf4llm | 0.835 | +0.072 [+0.056, +0.090] | ahead | 119 | 0 | 0 | 4.5 |
| unstructured | 0.767 | +0.140 [+0.115, +0.166] | ahead | 119 | 0 | 0 | 5.1 |
| ppstructure | 0.762 | +0.146 [+0.114, +0.180] | ahead | 119 | 0 | 0 | 75.3 |
| mineru | 0.761 | +0.146 [+0.093, +0.209] | ahead | 119 | 0 | 0 | 2.9 |

### 5 Reports with figures: captions on figures (decides)

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.782 | -0.124 [-0.234, -0.017] | unclear | 119 | 0 | 0 | 2.4 |
| unstructured | 0.679 | -0.021 [-0.098, +0.060] | unclear | 119 | 0 | 0 | 2.8 |
| docstruct_paddle | 0.658 | +0.000 [+0.000, +0.000] | level | 119 | 0 | 0 | 0.2 |
| docstruct | 0.658 |  |  | 119 | 0 | 0 | 0.2 |
| pymupdf4llm | 0.609 | +0.049 [-0.047, +0.163] | unclear | 119 | 0 | 0 | 0.5 |
| ppstructure | 0.554 | +0.104 [+0.014, +0.215] | unclear | 119 | 0 | 0 | 95.9 |
| mineru | 0.434 | +0.224 [+0.074, +0.371] | ahead | 119 | 0 | 0 | 3.2 |
| bare_paddle | 0.000 | +0.658 [+0.545, +0.769] | ahead | 119 | 0 | 0 | 0.0 |
| bare_tesseract | 0.000 | +0.658 [+0.545, +0.769] | ahead | 119 | 0 | 0 | 0.0 |

### 5 Reports with figures: figure_words on figures (guard)

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| bare_paddle | 0.981 | -0.083 [-0.108, -0.060] | behind | 65 | 0 | 0 | 0.0 |
| bare_tesseract | 0.981 | -0.083 [-0.108, -0.060] | behind | 65 | 0 | 0 | 0.0 |
| docstruct_paddle | 0.898 | +0.000 [+0.000, +0.000] | level | 65 | 0 | 0 | 0.2 |
| docstruct | 0.898 |  |  | 65 | 0 | 0 | 0.2 |
| pymupdf4llm | 0.896 | +0.002 [-0.044, +0.050] | unclear | 65 | 0 | 0 | 0.5 |
| docling | 0.870 | +0.027 [-0.047, +0.129] | unclear | 65 | 0 | 0 | 2.4 |
| unstructured | 0.773 | +0.125 [+0.013, +0.233] | unclear | 65 | 0 | 0 | 2.8 |
| ppstructure | 0.511 | +0.386 [+0.304, +0.482] | ahead | 65 | 0 | 0 | 95.9 |
| mineru | 0.217 | +0.680 [+0.574, +0.772] | ahead | 65 | 0 | 0 | 3.2 |

### 6 Magazines, newspapers: ordered_pairs on magazines (decides)

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| mineru | 0.866 | -0.087 [-0.189, +0.013] | unclear | 59 | 0 | 0 | 4.5 |
| docling | 0.863 | -0.084 [-0.157, -0.025] | behind | 59 | 0 | 0 | 8.3 |
| unstructured | 0.844 | -0.065 [-0.148, +0.018] | unclear | 59 | 0 | 0 | 8.3 |
| ppstructure | 0.826 | -0.047 [-0.134, +0.022] | unclear | 59 | 0 | 0 | 101.3 |
| bare_tesseract | 0.795 | -0.016 [-0.069, +0.046] | unclear | 59 | 0 | 0 | 2.1 |
| docstruct_paddle | 0.779 | +0.000 [+0.000, +0.000] | level | 59 | 0 | 0 | 3.6 |
| docstruct | 0.779 |  |  | 59 | 0 | 0 | 3.6 |
| pymupdf4llm | 0.551 | +0.228 [+0.049, +0.417] | ahead | 59 | 0 | 0 | 10.2 |
| bare_paddle | 0.331 | +0.449 [+0.315, +0.567] | ahead | 59 | 0 | 0 | 5.1 |

### 6 Magazines, newspapers: no_leak on magazines (guard)

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| mineru | 0.964 | -0.262 [-0.392, -0.141] | behind | 55 | 0 | 0 | 4.5 |
| ppstructure | 0.925 | -0.223 [-0.352, -0.099] | behind | 55 | 0 | 0 | 101.3 |
| docling | 0.859 | -0.157 [-0.282, -0.053] | behind | 55 | 0 | 0 | 8.3 |
| unstructured | 0.739 | -0.037 [-0.194, +0.157] | unclear | 55 | 0 | 0 | 8.3 |
| docstruct_paddle | 0.702 | +0.000 [+0.000, +0.000] | level | 55 | 0 | 0 | 3.6 |
| docstruct | 0.702 |  |  | 55 | 0 | 0 | 3.6 |
| pymupdf4llm | 0.679 | +0.023 [-0.170, +0.219] | unclear | 55 | 0 | 0 | 10.2 |
| bare_tesseract | 0.252 | +0.450 [+0.305, +0.590] | ahead | 55 | 0 | 0 | 2.1 |
| bare_paddle | 0.106 | +0.596 [+0.481, +0.707] | ahead | 55 | 0 | 0 | 5.1 |

### 7 Presentations: headings on slides (decides)

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.762 | -0.051 [-0.222, +0.138] | unclear | 42 | 0 | 0 | 3.5 |
| mineru | 0.749 | -0.037 [-0.250, +0.199] | unclear | 42 | 0 | 0 | 2.3 |
| docstruct_paddle | 0.712 | +0.000 [+0.000, +0.000] | level | 42 | 0 | 0 | 2.3 |
| docstruct | 0.712 |  |  | 42 | 0 | 0 | 2.3 |
| ppstructure | 0.681 | +0.031 [-0.157, +0.217] | unclear | 42 | 0 | 0 | 52.3 |
| unstructured | 0.574 | +0.138 [-0.161, +0.376] | unclear | 42 | 0 | 0 | 4.8 |
| pymupdf4llm | 0.460 | +0.251 [+0.037, +0.517] | ahead | 42 | 0 | 0 | 2.0 |
| bare_paddle | 0.000 | +0.712 [+0.559, +0.864] | ahead | 42 | 0 | 0 | 0.8 |
| bare_tesseract | 0.000 | +0.712 [+0.559, +0.864] | ahead | 42 | 0 | 0 | 0.8 |

### 7 Presentations: ordered_pairs on slides (guard)

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| bare_paddle | 0.971 | -0.048 [-0.120, +0.000] | unclear | 35 | 0 | 0 | 0.8 |
| mineru | 0.966 | -0.042 [-0.143, +0.018] | unclear | 35 | 0 | 0 | 2.3 |
| pymupdf4llm | 0.942 | -0.018 [-0.132, +0.072] | unclear | 35 | 0 | 0 | 2.0 |
| ppstructure | 0.926 | -0.002 [-0.129, +0.127] | unclear | 35 | 0 | 0 | 52.3 |
| docstruct_paddle | 0.924 | +0.000 [+0.000, +0.000] | level | 35 | 0 | 0 | 2.3 |
| docstruct | 0.924 |  |  | 35 | 0 | 0 | 2.3 |
| unstructured | 0.900 | +0.024 [-0.115, +0.167] | unclear | 35 | 0 | 0 | 4.8 |
| bare_tesseract | 0.894 | +0.030 [-0.076, +0.137] | unclear | 35 | 0 | 0 | 0.8 |
| docling | 0.886 | +0.038 [-0.121, +0.223] | unclear | 35 | 0 | 0 | 3.5 |

### 8 Mixed content: ordered_pairs on mixed (decides)

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| bare_tesseract | 0.910 | -0.068 [-0.113, -0.027] | behind | 84 | 0 | 0 | 1.6 |
| unstructured | 0.887 | -0.045 [-0.119, +0.024] | unclear | 84 | 0 | 0 | 4.4 |
| docling | 0.882 | -0.040 [-0.105, +0.022] | unclear | 84 | 0 | 0 | 7.4 |
| docstruct_paddle | 0.842 | +0.000 [+0.000, +0.000] | level | 84 | 0 | 0 | 4.9 |
| docstruct | 0.842 |  |  | 84 | 0 | 0 | 4.9 |
| pymupdf4llm | 0.793 | +0.049 [-0.042, +0.135] | unclear | 84 | 0 | 0 | 10.1 |
| ppstructure | 0.741 | +0.124 [+0.039, +0.217] | ahead | 69 | 15 | 0 | 214.6 |
| mineru | 0.685 | +0.157 [+0.066, +0.254] | ahead | 84 | 0 | 0 | 7.7 |
| bare_paddle | 0.619 | +0.223 [+0.152, +0.299] | ahead | 84 | 0 | 0 | 4.0 |

### 8 Mixed content: word_f1 on mixed (guard)

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| bare_paddle | 0.886 | -0.008 [-0.021, +0.002] | unclear | 43 | 0 | 0 | 4.0 |
| docstruct_paddle | 0.878 | +0.000 [+0.000, +0.000] | level | 43 | 0 | 0 | 4.9 |
| docstruct | 0.878 |  |  | 43 | 0 | 0 | 4.9 |
| docling | 0.877 | +0.001 [-0.023, +0.028] | unclear | 43 | 0 | 0 | 7.4 |
| bare_tesseract | 0.858 | +0.021 [-0.003, +0.052] | unclear | 43 | 0 | 0 | 1.6 |
| unstructured | 0.849 | +0.029 [-0.001, +0.070] | unclear | 43 | 0 | 0 | 4.4 |
| pymupdf4llm | 0.834 | +0.044 [+0.014, +0.087] | unclear | 43 | 0 | 0 | 10.1 |
| ppstructure | 0.775 | +0.102 [+0.011, +0.191] | unclear | 42 | 15 | 0 | 214.6 |
| mineru | 0.769 | +0.109 [+0.024, +0.212] | ahead | 43 | 0 | 0 | 7.7 |

### Indian languages: characters on indic (decides)

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| easyocr | 0.809 | -0.043 [-0.079, -0.008] | unclear | 360 | 80 | 160 | 3.7 |
| docstruct | 0.741 |  |  | 600 | 0 | 0 | 0.5 |
| bare_tesseract | 0.737 | +0.004 [-0.010, +0.019] | level | 600 | 0 | 0 | 0.3 |
| unstructured | 0.729 | +0.013 [-0.011, +0.038] | unclear | 600 | 0 | 0 | 1.7 |
| docstruct_tesseract | 0.719 | +0.022 [+0.009, +0.036] | unclear | 600 | 0 | 0 | 0.4 |
| docling_tesseract | 0.714 | +0.027 [+0.000, +0.054] | unclear | 600 | 0 | 0 | 1.8 |
| pymupdf4llm | 0.655 | +0.086 [+0.060, +0.113] | ahead | 600 | 0 | 0 | 0.8 |
| ppstructure | 0.618 | +0.086 [+0.036, +0.134] | ahead | 320 | 0 | 280 | 61.7 |
| docstruct_paddle | 0.592 | +0.180 [+0.135, +0.227] | ahead | 280 | 0 | 320 | 1.0 |
| bare_paddle | 0.588 | +0.185 [+0.138, +0.232] | ahead | 280 | 0 | 320 | 0.6 |

### Indian languages: word_f1 on indic (guard)

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docstruct | 0.643 |  |  | 600 | 0 | 0 | 0.5 |
| bare_tesseract | 0.641 | +0.002 [-0.012, +0.017] | level | 600 | 0 | 0 | 0.3 |
| docstruct_tesseract | 0.640 | +0.003 [-0.010, +0.017] | level | 600 | 0 | 0 | 0.4 |
| unstructured | 0.638 | +0.005 [-0.017, +0.030] | unclear | 600 | 0 | 0 | 1.7 |
| docling_tesseract | 0.610 | +0.033 [+0.008, +0.059] | unclear | 600 | 0 | 0 | 1.8 |
| easyocr | 0.605 | +0.107 [+0.071, +0.143] | ahead | 360 | 80 | 160 | 3.7 |
| pymupdf4llm | 0.523 | +0.120 [+0.096, +0.145] | ahead | 600 | 0 | 0 | 0.8 |
| docstruct_paddle | 0.488 | +0.188 [+0.147, +0.229] | ahead | 280 | 0 | 320 | 1.0 |
| bare_paddle | 0.481 | +0.195 [+0.154, +0.236] | ahead | 280 | 0 | 320 | 0.6 |
| ppstructure | 0.306 | +0.312 [+0.257, +0.367] | ahead | 320 | 0 | 280 | 61.7 |

## Every other measure


### word_f1 on figures

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| bare_paddle | 0.956 | -0.041 [-0.079, -0.011] | unclear | 98 | 0 | 0 | 0.0 |
| bare_tesseract | 0.956 | -0.041 [-0.079, -0.011] | unclear | 98 | 0 | 0 | 0.0 |
| docling | 0.915 | -0.000 [-0.046, +0.047] | unclear | 98 | 0 | 0 | 2.4 |
| docstruct_paddle | 0.915 | +0.000 [+0.000, +0.000] | level | 98 | 0 | 0 | 0.2 |
| docstruct | 0.915 |  |  | 98 | 0 | 0 | 0.2 |
| pymupdf4llm | 0.914 | +0.000 [-0.029, +0.032] | unclear | 98 | 0 | 0 | 0.5 |
| unstructured | 0.896 | +0.018 [-0.009, +0.043] | unclear | 98 | 0 | 0 | 2.8 |
| mineru | 0.893 | +0.022 [-0.025, +0.063] | unclear | 98 | 0 | 0 | 3.2 |
| ppstructure | 0.791 | +0.124 [+0.090, +0.166] | ahead | 98 | 0 | 0 | 95.9 |

### headings on figures

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.834 | -0.232 [-0.368, -0.128] | behind | 68 | 0 | 0 | 2.4 |
| mineru | 0.768 | -0.165 [-0.294, -0.051] | behind | 68 | 0 | 0 | 3.2 |
| unstructured | 0.764 | -0.161 [-0.303, -0.016] | unclear | 68 | 0 | 0 | 2.8 |
| pymupdf4llm | 0.747 | -0.145 [-0.251, -0.026] | behind | 68 | 0 | 0 | 0.5 |
| ppstructure | 0.704 | -0.102 [-0.250, +0.047] | unclear | 68 | 0 | 0 | 95.9 |
| docstruct_paddle | 0.602 | +0.000 [+0.000, +0.000] | level | 68 | 0 | 0 | 0.2 |
| docstruct | 0.602 |  |  | 68 | 0 | 0 | 0.2 |
| bare_paddle | 0.000 | +0.602 [+0.481, +0.727] | ahead | 68 | 0 | 0 | 0.0 |
| bare_tesseract | 0.000 | +0.602 [+0.481, +0.727] | ahead | 68 | 0 | 0 | 0.0 |

### no_leak on figures

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| ppstructure | 0.926 | -0.203 [-0.368, -0.067] | behind | 86 | 0 | 0 | 95.9 |
| mineru | 0.903 | -0.180 [-0.363, -0.021] | behind | 86 | 0 | 0 | 3.2 |
| pymupdf4llm | 0.899 | -0.177 [-0.338, -0.045] | behind | 86 | 0 | 0 | 0.5 |
| docling | 0.890 | -0.168 [-0.336, -0.032] | behind | 86 | 0 | 0 | 2.4 |
| docstruct_paddle | 0.722 | +0.000 [+0.000, +0.000] | level | 86 | 0 | 0 | 0.2 |
| docstruct | 0.722 |  |  | 86 | 0 | 0 | 0.2 |
| unstructured | 0.618 | +0.104 [-0.144, +0.349] | unclear | 86 | 0 | 0 | 2.8 |
| bare_paddle | 0.000 | +0.722 [+0.578, +0.844] | ahead | 86 | 0 | 0 | 0.0 |
| bare_tesseract | 0.000 | +0.722 [+0.578, +0.844] | ahead | 86 | 0 | 0 | 0.0 |

### chart_words on made_charts

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| bare_paddle | 1.000 |  |  | 24 | 0 | 0 | 0.0 |
| docling | 1.000 |  |  | 24 | 0 | 0 | 1.5 |
| pymupdf4llm | 1.000 |  |  | 24 | 0 | 0 | 0.3 |
| unstructured | 0.875 |  |  | 24 | 0 | 0 | 2.2 |
| ppstructure | 0.443 |  |  | 24 | 0 | 0 | 33.7 |

### word_f1 on magazines

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.932 | -0.006 [-0.022, +0.017] | unclear | 60 | 0 | 0 | 8.3 |
| docstruct_paddle | 0.927 | +0.000 [+0.000, +0.000] | level | 60 | 0 | 0 | 3.6 |
| docstruct | 0.927 |  |  | 60 | 0 | 0 | 3.6 |
| mineru | 0.926 | +0.001 [-0.023, +0.032] | unclear | 60 | 0 | 0 | 4.5 |
| bare_paddle | 0.926 | +0.001 [-0.003, +0.006] | level | 60 | 0 | 0 | 5.1 |
| unstructured | 0.915 | +0.012 [-0.013, +0.046] | unclear | 60 | 0 | 0 | 8.3 |
| bare_tesseract | 0.908 | +0.019 [-0.007, +0.054] | unclear | 60 | 0 | 0 | 2.1 |
| ppstructure | 0.849 | +0.078 [+0.039, +0.122] | ahead | 60 | 0 | 0 | 101.3 |
| pymupdf4llm | 0.809 | +0.118 [+0.049, +0.218] | ahead | 60 | 0 | 0 | 10.2 |

### headings on magazines

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| mineru | 0.750 | -0.196 [-0.305, -0.115] | behind | 55 | 0 | 0 | 4.5 |
| docling | 0.693 | -0.140 [-0.252, -0.048] | behind | 55 | 0 | 0 | 8.3 |
| ppstructure | 0.618 | -0.064 [-0.170, +0.038] | unclear | 55 | 0 | 0 | 101.3 |
| unstructured | 0.570 | -0.016 [-0.133, +0.082] | unclear | 55 | 0 | 0 | 8.3 |
| docstruct_paddle | 0.554 | +0.000 [+0.000, +0.000] | level | 55 | 0 | 0 | 3.6 |
| docstruct | 0.554 |  |  | 55 | 0 | 0 | 3.6 |
| pymupdf4llm | 0.450 | +0.103 [-0.016, +0.199] | unclear | 55 | 0 | 0 | 10.2 |
| bare_paddle | 0.000 | +0.554 [+0.471, +0.624] | ahead | 55 | 0 | 0 | 5.1 |
| bare_tesseract | 0.000 | +0.554 [+0.471, +0.624] | ahead | 55 | 0 | 0 | 2.1 |

### captions on magazines

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.463 | -0.363 [-0.670, -0.026] | behind | 28 | 0 | 0 | 8.3 |
| ppstructure | 0.394 | -0.294 [-0.530, -0.046] | behind | 28 | 0 | 0 | 101.3 |
| unstructured | 0.386 | -0.286 [-0.608, +0.052] | unclear | 28 | 0 | 0 | 8.3 |
| mineru | 0.365 | -0.264 [-0.511, +0.020] | unclear | 28 | 0 | 0 | 4.5 |
| docstruct_paddle | 0.100 | +0.000 [+0.000, +0.000] | level | 28 | 0 | 0 | 3.6 |
| docstruct | 0.100 |  |  | 28 | 0 | 0 | 3.6 |
| pymupdf4llm | 0.022 | +0.078 [-0.032, +0.200] | unclear | 28 | 0 | 0 | 10.2 |
| bare_paddle | 0.000 | +0.100 [+0.028, +0.180] | ahead | 28 | 0 | 0 | 5.1 |
| bare_tesseract | 0.000 | +0.100 [+0.028, +0.180] | ahead | 28 | 0 | 0 | 2.1 |

### teds on magazines

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| mineru | 0.718 | -0.291 [-0.530, -0.047] | behind | 6 | 0 | 0 | 4.5 |
| docling | 0.542 | -0.115 [-0.389, +0.116] | unclear | 6 | 0 | 0 | 8.3 |
| docstruct_paddle | 0.427 | +0.000 [+0.000, +0.000] | level | 6 | 0 | 0 | 3.6 |
| docstruct | 0.427 |  |  | 6 | 0 | 0 | 3.6 |
| ppstructure | 0.346 | +0.081 [-0.389, +0.667] | unclear | 6 | 0 | 0 | 101.3 |
| unstructured | 0.335 | +0.092 [-0.176, +0.393] | unclear | 6 | 0 | 0 | 8.3 |
| pymupdf4llm | 0.101 | +0.326 [-0.008, +0.683] | unclear | 6 | 0 | 0 | 10.2 |
| bare_paddle | 0.000 | +0.427 [+0.196, +0.684] | ahead | 6 | 0 | 0 | 5.1 |
| bare_tesseract | 0.000 | +0.427 [+0.196, +0.684] | ahead | 6 | 0 | 0 | 2.1 |

### word_f1 on manuals

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| bare_paddle | 0.961 | -0.008 [-0.019, +0.000] | level | 102 | 0 | 0 | 0.0 |
| bare_tesseract | 0.961 | -0.008 [-0.019, +0.000] | level | 102 | 0 | 0 | 0.0 |
| docstruct_paddle | 0.953 | +0.000 [+0.000, +0.000] | level | 102 | 0 | 0 | 0.1 |
| docstruct | 0.953 |  |  | 102 | 0 | 0 | 0.1 |
| pymupdf4llm | 0.950 | +0.003 [-0.010, +0.022] | unclear | 102 | 0 | 0 | 0.4 |
| docling | 0.942 | +0.011 [-0.001, +0.025] | unclear | 102 | 0 | 0 | 0.8 |
| unstructured | 0.938 | +0.015 [-0.006, +0.053] | unclear | 102 | 0 | 0 | 4.4 |
| mineru | 0.914 | +0.039 [+0.005, +0.092] | unclear | 102 | 0 | 0 | 2.6 |
| ppstructure | 0.871 | +0.082 [+0.049, +0.123] | ahead | 102 | 0 | 0 | 58.1 |

### no_leak on manuals

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.961 | -0.142 [-0.270, -0.043] | behind | 94 | 0 | 0 | 0.8 |
| mineru | 0.933 | -0.114 [-0.236, -0.030] | behind | 94 | 0 | 0 | 2.6 |
| pymupdf4llm | 0.931 | -0.112 [-0.249, +0.026] | unclear | 94 | 0 | 0 | 0.4 |
| ppstructure | 0.904 | -0.085 [-0.217, +0.039] | unclear | 94 | 0 | 0 | 58.1 |
| docstruct_paddle | 0.819 | +0.000 [+0.000, +0.000] | level | 94 | 0 | 0 | 0.1 |
| docstruct | 0.819 |  |  | 94 | 0 | 0 | 0.1 |
| unstructured | 0.442 | +0.377 [+0.170, +0.566] | ahead | 94 | 0 | 0 | 4.4 |
| bare_paddle | 0.016 | +0.803 [+0.705, +0.887] | ahead | 94 | 0 | 0 | 0.0 |
| bare_tesseract | 0.016 | +0.803 [+0.705, +0.887] | ahead | 94 | 0 | 0 | 0.0 |

### figure_words on manuals

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| unstructured | 0.798 | -0.004 [-0.016, +0.000] | level | 5 | 0 | 0 | 4.4 |
| bare_paddle | 0.797 | -0.003 [-0.010, +0.000] | level | 5 | 0 | 0 | 0.0 |
| bare_tesseract | 0.797 | -0.003 [-0.010, +0.000] | level | 5 | 0 | 0 | 0.0 |
| docstruct_paddle | 0.794 | +0.000 [+0.000, +0.000] | level | 5 | 0 | 0 | 0.1 |
| docstruct | 0.794 |  |  | 5 | 0 | 0 | 0.1 |
| docling | 0.775 | +0.019 [+0.000, +0.072] | unclear | 5 | 0 | 0 | 0.8 |
| pymupdf4llm | 0.765 | +0.029 [+0.000, +0.109] | unclear | 5 | 0 | 0 | 0.4 |
| ppstructure | 0.574 | +0.220 [+0.000, +0.448] | unclear | 5 | 0 | 0 | 58.1 |
| mineru | 0.389 | +0.405 [+0.000, +0.948] | unclear | 5 | 0 | 0 | 2.6 |

### captions on manuals

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 1.000 | -0.857 [-0.857, -0.857] | behind | 1 | 0 | 0 | 0.8 |
| pymupdf4llm | 1.000 | -0.857 [-0.857, -0.857] | behind | 1 | 0 | 0 | 0.4 |
| unstructured | 1.000 | -0.857 [-0.857, -0.857] | behind | 1 | 0 | 0 | 4.4 |
| ppstructure | 1.000 | -0.857 [-0.857, -0.857] | behind | 1 | 0 | 0 | 58.1 |
| mineru | 1.000 | -0.857 [-0.857, -0.857] | behind | 1 | 0 | 0 | 2.6 |
| docstruct_paddle | 0.143 | +0.000 [+0.000, +0.000] | level | 1 | 0 | 0 | 0.1 |
| docstruct | 0.143 |  |  | 1 | 0 | 0 | 0.1 |
| bare_paddle | 0.000 | +0.143 [+0.143, +0.143] | ahead | 1 | 0 | 0 | 0.0 |
| bare_tesseract | 0.000 | +0.143 [+0.143, +0.143] | ahead | 1 | 0 | 0 | 0.0 |

### no_leak on mixed

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| mineru | 0.984 | -0.235 [-0.366, -0.118] | behind | 64 | 0 | 0 | 7.7 |
| docling | 0.943 | -0.194 [-0.318, -0.090] | behind | 64 | 0 | 0 | 7.4 |
| ppstructure | 0.925 | -0.171 [-0.318, -0.016] | unclear | 56 | 15 | 0 | 214.6 |
| docstruct_paddle | 0.749 | +0.000 [+0.000, +0.000] | level | 64 | 0 | 0 | 4.9 |
| docstruct | 0.749 |  |  | 64 | 0 | 0 | 4.9 |
| pymupdf4llm | 0.735 | +0.014 [-0.145, +0.175] | unclear | 64 | 0 | 0 | 10.1 |
| unstructured | 0.483 | +0.266 [+0.101, +0.433] | ahead | 64 | 0 | 0 | 4.4 |
| bare_tesseract | 0.108 | +0.641 [+0.533, +0.746] | ahead | 64 | 0 | 0 | 1.6 |
| bare_paddle | 0.044 | +0.706 [+0.608, +0.800] | ahead | 64 | 0 | 0 | 4.0 |

### headings on mixed

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| mineru | 0.836 | -0.152 [-0.272, -0.050] | behind | 50 | 0 | 0 | 7.7 |
| docling | 0.805 | -0.121 [-0.257, -0.005] | unclear | 50 | 0 | 0 | 7.4 |
| unstructured | 0.754 | -0.070 [-0.203, +0.063] | unclear | 50 | 0 | 0 | 4.4 |
| ppstructure | 0.730 | -0.053 [-0.200, +0.071] | unclear | 43 | 15 | 0 | 214.6 |
| docstruct_paddle | 0.684 | +0.000 [+0.000, +0.000] | level | 50 | 0 | 0 | 4.9 |
| docstruct | 0.684 |  |  | 50 | 0 | 0 | 4.9 |
| pymupdf4llm | 0.547 | +0.138 [-0.014, +0.290] | unclear | 50 | 0 | 0 | 10.1 |
| bare_paddle | 0.000 | +0.684 [+0.582, +0.780] | ahead | 50 | 0 | 0 | 4.0 |
| bare_tesseract | 0.000 | +0.684 [+0.582, +0.780] | ahead | 50 | 0 | 0 | 1.6 |

### captions on mixed

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.692 | -0.289 [-0.558, -0.001] | unclear | 22 | 0 | 0 | 7.4 |
| mineru | 0.548 | -0.146 [-0.387, +0.083] | unclear | 22 | 0 | 0 | 7.7 |
| ppstructure | 0.544 | -0.142 [-0.390, +0.108] | unclear | 22 | 15 | 0 | 214.6 |
| docstruct_paddle | 0.403 | +0.000 [+0.000, +0.000] | level | 22 | 0 | 0 | 4.9 |
| docstruct | 0.403 |  |  | 22 | 0 | 0 | 4.9 |
| unstructured | 0.384 | +0.019 [-0.252, +0.287] | unclear | 22 | 0 | 0 | 4.4 |
| pymupdf4llm | 0.208 | +0.194 [-0.092, +0.468] | unclear | 22 | 0 | 0 | 10.1 |
| bare_paddle | 0.000 | +0.403 [+0.235, +0.580] | ahead | 22 | 0 | 0 | 4.0 |
| bare_tesseract | 0.000 | +0.403 [+0.235, +0.580] | ahead | 22 | 0 | 0 | 1.6 |

### teds on mixed

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| mineru | 0.813 | -0.255 [-0.524, -0.040] | behind | 14 | 0 | 0 | 7.7 |
| docling | 0.804 | -0.245 [-0.558, +0.094] | unclear | 14 | 0 | 0 | 7.4 |
| ppstructure | 0.712 | -0.153 [-0.360, +0.033] | unclear | 14 | 15 | 0 | 214.6 |
| docstruct_paddle | 0.559 | +0.000 [+0.000, +0.000] | level | 14 | 0 | 0 | 4.9 |
| docstruct | 0.559 |  |  | 14 | 0 | 0 | 4.9 |
| unstructured | 0.439 | +0.120 [-0.233, +0.446] | unclear | 14 | 0 | 0 | 4.4 |
| pymupdf4llm | 0.424 | +0.135 [-0.260, +0.532] | unclear | 14 | 0 | 0 | 10.1 |
| bare_paddle | 0.000 | +0.559 [+0.350, +0.761] | ahead | 14 | 0 | 0 | 4.0 |
| bare_tesseract | 0.000 | +0.559 [+0.350, +0.761] | ahead | 14 | 0 | 0 | 1.6 |

### ordered_pairs on scans_made

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| bare_tesseract | 0.904 | -0.001 [-0.044, +0.042] | unclear | 95 | 0 | 0 | 2.9 |
| docstruct_paddle | 0.903 | +0.000 [+0.000, +0.000] | level | 95 | 0 | 0 | 4.1 |
| docstruct | 0.903 |  |  | 95 | 0 | 0 | 4.1 |
| unstructured | 0.888 | +0.015 [-0.042, +0.072] | unclear | 95 | 0 | 0 | 5.5 |
| docling | 0.870 | +0.033 [-0.016, +0.077] | unclear | 95 | 0 | 0 | 4.3 |
| ppstructure | 0.734 | +0.167 [+0.078, +0.250] | ahead | 93 | 2 | 0 | 142.7 |
| mineru | 0.692 | +0.211 [+0.111, +0.315] | ahead | 95 | 0 | 0 | 6.1 |
| pymupdf4llm | 0.627 | +0.276 [+0.179, +0.379] | ahead | 95 | 0 | 0 | 9.9 |
| bare_paddle | 0.605 | +0.298 [+0.221, +0.377] | ahead | 95 | 0 | 0 | 2.0 |

### headings on scans_made

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.880 | -0.221 [-0.353, -0.092] | behind | 58 | 0 | 0 | 4.3 |
| mineru | 0.848 | -0.188 [-0.325, -0.057] | behind | 58 | 0 | 0 | 6.1 |
| ppstructure | 0.843 | -0.183 [-0.323, -0.044] | behind | 58 | 2 | 0 | 142.7 |
| unstructured | 0.718 | -0.058 [-0.233, +0.124] | unclear | 58 | 0 | 0 | 5.5 |
| docstruct_paddle | 0.660 | +0.000 [+0.000, +0.000] | level | 58 | 0 | 0 | 4.1 |
| docstruct | 0.660 |  |  | 58 | 0 | 0 | 4.1 |
| pymupdf4llm | 0.379 | +0.280 [+0.107, +0.450] | ahead | 58 | 0 | 0 | 9.9 |
| bare_paddle | 0.000 | +0.660 [+0.565, +0.754] | ahead | 58 | 0 | 0 | 2.0 |
| bare_tesseract | 0.000 | +0.660 [+0.565, +0.754] | ahead | 58 | 0 | 0 | 2.9 |

### no_leak on scans_made

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| mineru | 0.971 | -0.271 [-0.385, -0.165] | behind | 94 | 0 | 0 | 6.1 |
| ppstructure | 0.964 | -0.270 [-0.380, -0.163] | behind | 92 | 2 | 0 | 142.7 |
| docling | 0.956 | -0.256 [-0.371, -0.150] | behind | 94 | 0 | 0 | 4.3 |
| docstruct_paddle | 0.700 | +0.000 [+0.000, +0.000] | level | 94 | 0 | 0 | 4.1 |
| docstruct | 0.700 |  |  | 94 | 0 | 0 | 4.1 |
| pymupdf4llm | 0.546 | +0.154 [+0.022, +0.292] | ahead | 94 | 0 | 0 | 9.9 |
| unstructured | 0.522 | +0.178 [+0.027, +0.328] | ahead | 94 | 0 | 0 | 5.5 |
| bare_tesseract | 0.114 | +0.586 [+0.488, +0.678] | ahead | 94 | 0 | 0 | 2.9 |
| bare_paddle | 0.064 | +0.636 [+0.549, +0.721] | ahead | 94 | 0 | 0 | 2.0 |

### captions on scans_made

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.737 | -0.094 [-0.235, +0.050] | unclear | 51 | 0 | 0 | 4.3 |
| docstruct_paddle | 0.643 | +0.000 [+0.000, +0.000] | level | 51 | 0 | 0 | 4.1 |
| docstruct | 0.643 |  |  | 51 | 0 | 0 | 4.1 |
| mineru | 0.614 | +0.029 [-0.139, +0.194] | unclear | 51 | 0 | 0 | 6.1 |
| ppstructure | 0.583 | +0.061 [-0.106, +0.222] | unclear | 51 | 2 | 0 | 142.7 |
| unstructured | 0.339 | +0.305 [+0.126, +0.486] | ahead | 51 | 0 | 0 | 5.5 |
| pymupdf4llm | 0.177 | +0.466 [+0.291, +0.627] | ahead | 51 | 0 | 0 | 9.9 |
| bare_paddle | 0.000 | +0.643 [+0.539, +0.744] | ahead | 51 | 0 | 0 | 2.0 |
| bare_tesseract | 0.000 | +0.643 [+0.539, +0.744] | ahead | 51 | 0 | 0 | 2.9 |

### teds on scans_made

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.776 | -0.151 [-0.309, -0.001] | unclear | 31 | 0 | 0 | 4.3 |
| ppstructure | 0.725 | -0.100 [-0.266, +0.056] | unclear | 31 | 2 | 0 | 142.7 |
| mineru | 0.682 | -0.057 [-0.253, +0.148] | unclear | 31 | 0 | 0 | 6.1 |
| docstruct_paddle | 0.625 | +0.000 [+0.000, +0.000] | level | 31 | 0 | 0 | 4.1 |
| docstruct | 0.625 |  |  | 31 | 0 | 0 | 4.1 |
| unstructured | 0.571 | +0.054 [-0.147, +0.260] | unclear | 31 | 0 | 0 | 5.5 |
| pymupdf4llm | 0.330 | +0.295 [+0.068, +0.511] | ahead | 31 | 0 | 0 | 9.9 |
| bare_paddle | 0.000 | +0.625 [+0.501, +0.743] | ahead | 31 | 0 | 0 | 2.0 |
| bare_tesseract | 0.000 | +0.625 [+0.501, +0.743] | ahead | 31 | 0 | 0 | 2.9 |

### order_tests on scans_real

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.366 | -0.019 [-0.101, +0.058] | unclear | 83 | 0 | 0 | 5.0 |
| docstruct_paddle | 0.347 | +0.000 [+0.000, +0.000] | level | 83 | 0 | 0 | 3.6 |
| docstruct | 0.347 |  |  | 83 | 0 | 0 | 3.6 |
| ppstructure | 0.317 | +0.035 [-0.077, +0.152] | unclear | 82 | 1 | 0 | 138.4 |
| mineru | 0.306 | +0.041 [-0.059, +0.143] | unclear | 83 | 0 | 0 | 3.0 |
| bare_paddle | 0.285 | +0.062 [+0.022, +0.110] | ahead | 83 | 0 | 0 | 2.1 |
| bare_tesseract | 0.279 | +0.068 [+0.000, +0.140] | unclear | 83 | 0 | 0 | 4.3 |
| unstructured | 0.272 | +0.075 [-0.008, +0.167] | unclear | 83 | 0 | 0 | 10.4 |
| pymupdf4llm | 0.176 | +0.172 [+0.072, +0.274] | ahead | 83 | 0 | 0 | 10.1 |

### word_f1 on slides

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docstruct_paddle | 0.903 | +0.000 [+0.000, +0.000] | level | 45 | 0 | 0 | 2.3 |
| docstruct | 0.903 |  |  | 45 | 0 | 0 | 2.3 |
| bare_paddle | 0.902 | +0.001 [+0.000, +0.002] | level | 45 | 0 | 0 | 0.8 |
| docling | 0.890 | +0.012 [+0.004, +0.024] | unclear | 45 | 0 | 0 | 3.5 |
| pymupdf4llm | 0.889 | +0.014 [-0.003, +0.031] | unclear | 45 | 0 | 0 | 2.0 |
| bare_tesseract | 0.857 | +0.046 [+0.010, +0.097] | unclear | 45 | 0 | 0 | 0.8 |
| mineru | 0.856 | +0.046 [-0.015, +0.108] | unclear | 45 | 0 | 0 | 2.3 |
| unstructured | 0.851 | +0.052 [-0.026, +0.169] | unclear | 45 | 0 | 0 | 4.8 |
| ppstructure | 0.835 | +0.068 [+0.026, +0.116] | ahead | 45 | 0 | 0 | 52.3 |

### captions on slides

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| bare_paddle | 0.000 | +0.000 [+0.000, +0.000] | level | 2 | 0 | 0 | 0.8 |
| bare_tesseract | 0.000 | +0.000 [+0.000, +0.000] | level | 2 | 0 | 0 | 0.8 |
| docling | 0.000 | +0.000 [+0.000, +0.000] | level | 2 | 0 | 0 | 3.5 |
| pymupdf4llm | 0.000 | +0.000 [+0.000, +0.000] | level | 2 | 0 | 0 | 2.0 |
| unstructured | 0.000 | +0.000 [+0.000, +0.000] | level | 2 | 0 | 0 | 4.8 |
| ppstructure | 0.000 | +0.000 [+0.000, +0.000] | level | 2 | 0 | 0 | 52.3 |
| mineru | 0.000 | +0.000 [+0.000, +0.000] | level | 2 | 0 | 0 | 2.3 |
| docstruct_paddle | 0.000 | +0.000 [+0.000, +0.000] | level | 2 | 0 | 0 | 2.3 |
| docstruct | 0.000 |  |  | 2 | 0 | 0 | 2.3 |

### no_leak on slides

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| ppstructure | 0.733 | -0.432 [-0.765, -0.147] | behind | 17 | 0 | 0 | 52.3 |
| mineru | 0.627 | -0.326 [-0.766, +0.193] | unclear | 17 | 0 | 0 | 2.3 |
| pymupdf4llm | 0.490 | -0.189 [-0.571, +0.105] | unclear | 17 | 0 | 0 | 2.0 |
| unstructured | 0.437 | -0.136 [-0.570, +0.303] | unclear | 17 | 0 | 0 | 4.8 |
| docling | 0.426 | -0.125 [-0.563, +0.300] | unclear | 17 | 0 | 0 | 3.5 |
| docstruct_paddle | 0.301 | +0.000 [+0.000, +0.000] | level | 17 | 0 | 0 | 2.3 |
| docstruct | 0.301 |  |  | 17 | 0 | 0 | 2.3 |
| bare_tesseract | 0.297 | +0.004 [-0.357, +0.368] | unclear | 17 | 0 | 0 | 0.8 |
| bare_paddle | 0.029 | +0.272 [+0.060, +0.527] | ahead | 17 | 0 | 0 | 0.8 |

### teds on slides

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 1.000 | +0.000 [+0.000, +0.000] | level | 3 | 0 | 0 | 3.5 |
| ppstructure | 1.000 | +0.000 [+0.000, +0.000] | level | 3 | 0 | 0 | 52.3 |
| docstruct_paddle | 1.000 | +0.000 [+0.000, +0.000] | level | 3 | 0 | 0 | 2.3 |
| docstruct | 1.000 |  |  | 3 | 0 | 0 | 2.3 |
| mineru | 0.993 | +0.007 [+0.000, +0.011] | level | 3 | 0 | 0 | 2.3 |
| unstructured | 0.705 | +0.295 [+0.192, +0.500] | ahead | 3 | 0 | 0 | 4.8 |
| pymupdf4llm | 0.666 | +0.333 [+0.000, +1.000] | unclear | 3 | 0 | 0 | 2.0 |
| bare_paddle | 0.000 | +1.000 [+1.000, +1.000] | ahead | 3 | 0 | 0 | 0.8 |
| bare_tesseract | 0.000 | +1.000 [+1.000, +1.000] | ahead | 3 | 0 | 0 | 0.8 |

### found on tables_real

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.931 | -0.031 [-0.094, +0.025] | unclear | 160 | 0 | 0 | 7.1 |
| ppstructure | 0.931 | -0.031 [-0.101, +0.031] | unclear | 159 | 1 | 0 | 115.2 |
| mineru | 0.919 | -0.019 [-0.081, +0.050] | unclear | 160 | 0 | 0 | 4.5 |
| unstructured | 0.912 | -0.013 [-0.087, +0.062] | unclear | 160 | 0 | 0 | 4.9 |
| docstruct_paddle | 0.900 | +0.000 [+0.000, +0.000] | level | 160 | 0 | 0 | 0.1 |
| docstruct | 0.900 |  |  | 160 | 0 | 0 | 0.1 |
| pymupdf4llm | 0.881 | +0.019 [-0.050, +0.094] | unclear | 160 | 0 | 0 | 0.8 |
| bare_paddle | 0.000 | +0.900 [+0.850, +0.944] | ahead | 160 | 0 | 0 | 0.0 |
| bare_tesseract | 0.000 | +0.900 [+0.850, +0.944] | ahead | 160 | 0 | 0 | 0.0 |

### paragraph_in_chunk on figures

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docstruct_paddle | 0.975 | +0.000 [+0.000, +0.000] | level | 103 | 0 | 0 | 0.2 |
| docstruct | 0.975 |  |  | 103 | 0 | 0 | 0.2 |
| pymupdf4llm | 0.956 | +0.019 [-0.020, +0.069] | unclear | 103 | 0 | 0 | 0.5 |
| docling | 0.939 | +0.037 [-0.013, +0.094] | unclear | 103 | 0 | 0 | 2.4 |
| unstructured | 0.801 | +0.174 [+0.104, +0.259] | ahead | 103 | 0 | 0 | 2.8 |
| bare_paddle |  |  |  | 0 | 0 | 0 | 0.0 |
| bare_tesseract |  |  |  | 0 | 0 | 0 | 0.0 |
| ppstructure |  |  |  | 0 | 0 | 0 | 95.9 |
| mineru |  |  |  | 0 | 0 | 0 | 3.2 |

### chunk_words on figures

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docstruct_paddle | 157.294 | +0.000 [+0.000, +0.000] |  | 120 | 0 | 0 | 0.2 |
| docstruct | 157.294 |  |  | 120 | 0 | 0 | 0.2 |
| pymupdf4llm | 130.301 | +26.993 [+3.249, +50.665] |  | 120 | 0 | 0 | 0.5 |
| docling | 109.894 | +47.400 [+24.345, +73.173] |  | 120 | 0 | 0 | 2.4 |
| unstructured | 59.292 | +98.002 [+75.537, +123.500] |  | 120 | 0 | 0 | 2.8 |
| bare_paddle |  |  |  | 0 | 0 | 0 | 0.0 |
| bare_tesseract |  |  |  | 0 | 0 | 0 | 0.0 |
| ppstructure |  |  |  | 0 | 0 | 0 | 95.9 |
| mineru |  |  |  | 0 | 0 | 0 | 3.2 |

### pair_in_chunk on forms

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.765 | -0.001 [-0.036, +0.035] | unclear | 117 | 0 | 0 | 3.1 |
| docstruct_paddle | 0.764 | +0.000 [+0.000, +0.000] | level | 117 | 0 | 0 | 2.1 |
| docstruct | 0.764 |  |  | 117 | 0 | 0 | 2.1 |
| unstructured | 0.450 | +0.314 [+0.267, +0.361] | ahead | 117 | 0 | 0 | 5.1 |
| pymupdf4llm | 0.211 | +0.553 [+0.482, +0.623] | ahead | 117 | 0 | 0 | 4.5 |
| bare_paddle |  |  |  | 0 | 0 | 0 | 2.8 |
| bare_tesseract |  |  |  | 0 | 0 | 0 | 1.2 |
| ppstructure |  |  |  | 0 | 0 | 0 | 75.3 |
| mineru |  |  |  | 0 | 0 | 0 | 2.9 |

### words_with_caption on made_charts

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| unstructured | 0.875 |  |  | 24 | 0 | 0 | 2.2 |
| pymupdf4llm | 0.010 |  |  | 24 | 0 | 0 | 0.3 |
| docling | 0.000 |  |  | 24 | 0 | 0 | 1.5 |
| bare_paddle |  |  |  | 0 | 0 | 0 | 0.0 |
| ppstructure |  |  |  | 0 | 0 | 0 | 33.7 |

### value_after_label on made_forms

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| pymupdf4llm | 1.000 |  |  | 24 | 0 | 0 | 0.3 |
| ppstructure | 1.000 |  |  | 24 | 0 | 0 | 33.2 |
| docling | 0.000 |  |  | 24 | 0 | 0 | 1.3 |
| unstructured | 0.000 |  |  | 24 | 0 | 0 | 2.0 |

### ticks_told_apart on made_forms

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| pymupdf4llm | 0.542 |  |  | 24 | 0 | 0 | 0.3 |
| docling | 0.083 |  |  | 24 | 0 | 0 | 1.3 |
| unstructured | 0.000 |  |  | 24 | 0 | 0 | 2.0 |
| ppstructure | 0.000 |  |  | 24 | 0 | 0 | 33.2 |

### warning_with_step on made_manuals

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 1.000 |  |  | 24 | 0 | 0 | 1.3 |
| pymupdf4llm | 1.000 |  |  | 24 | 0 | 0 | 0.6 |
| unstructured | 1.000 |  |  | 24 | 0 | 0 | 6.6 |
| ppstructure |  |  |  | 0 | 0 | 0 | 173.4 |

### slide_is_chunk on made_slides

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 1.000 |  |  | 24 | 0 | 0 | 10.8 |
| pymupdf4llm | 1.000 |  |  | 24 | 0 | 0 | 2.2 |
| unstructured | 0.339 |  |  | 24 | 0 | 0 | 19.5 |
| ppstructure |  |  |  | 0 | 0 | 0 | 332.2 |

### one_table on made_tables

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| pymupdf4llm | 0.447 |  |  | 24 | 0 | 0 | 2.1 |
| ppstructure | 0.440 |  |  | 24 | 0 | 0 | 272.1 |
| unstructured | 0.366 |  |  | 24 | 0 | 0 | 10.6 |
| docling | 0.239 |  |  | 24 | 0 | 0 | 8.2 |

### row_with_head on made_tables

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| pymupdf4llm | 0.734 |  |  | 24 | 0 | 0 | 2.1 |
| unstructured | 0.559 |  |  | 24 | 0 | 0 | 10.6 |
| docling | 0.110 |  |  | 24 | 0 | 0 | 8.2 |
| ppstructure |  |  |  | 0 | 0 | 0 | 272.1 |

### paragraph_in_chunk on magazines

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docstruct_paddle | 0.947 | +0.000 [+0.000, +0.000] | level | 56 | 0 | 0 | 3.6 |
| docstruct | 0.947 |  |  | 56 | 0 | 0 | 3.6 |
| docling | 0.934 | +0.013 [-0.023, +0.072] | unclear | 56 | 0 | 0 | 8.3 |
| unstructured | 0.844 | +0.104 [+0.020, +0.174] | unclear | 56 | 0 | 0 | 8.3 |
| pymupdf4llm | 0.765 | +0.182 [+0.073, +0.309] | ahead | 56 | 0 | 0 | 10.2 |
| bare_paddle |  |  |  | 0 | 0 | 0 | 5.1 |
| bare_tesseract |  |  |  | 0 | 0 | 0 | 2.1 |
| ppstructure |  |  |  | 0 | 0 | 0 | 101.3 |
| mineru |  |  |  | 0 | 0 | 0 | 4.5 |

### chunk_words on magazines

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docstruct_paddle | 262.159 | +0.000 [+0.000, +0.000] |  | 60 | 0 | 0 | 3.6 |
| docstruct | 262.159 |  |  | 60 | 0 | 0 | 3.6 |
| pymupdf4llm | 134.940 | +126.213 [+47.524, +193.291] |  | 56 | 0 | 0 | 10.2 |
| docling | 106.267 | +159.081 [+101.285, +217.266] |  | 59 | 0 | 0 | 8.3 |
| unstructured | 58.154 | +204.004 [+134.745, +271.908] |  | 60 | 0 | 0 | 8.3 |
| bare_paddle |  |  |  | 0 | 0 | 0 | 5.1 |
| bare_tesseract |  |  |  | 0 | 0 | 0 | 2.1 |
| ppstructure |  |  |  | 0 | 0 | 0 | 101.3 |
| mineru |  |  |  | 0 | 0 | 0 | 4.5 |

### chunk_words on manuals

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docstruct_paddle | 223.525 | +0.000 [+0.000, +0.000] |  | 102 | 0 | 0 | 0.1 |
| docstruct | 223.525 |  |  | 102 | 0 | 0 | 0.1 |
| pymupdf4llm | 107.494 | +116.031 [+91.289, +139.998] |  | 102 | 0 | 0 | 0.4 |
| docling | 90.826 | +132.699 [+109.218, +159.658] |  | 102 | 0 | 0 | 0.8 |
| unstructured | 55.973 | +167.552 [+140.425, +197.640] |  | 102 | 0 | 0 | 4.4 |
| bare_paddle |  |  |  | 0 | 0 | 0 | 0.0 |
| bare_tesseract |  |  |  | 0 | 0 | 0 | 0.0 |
| ppstructure |  |  |  | 0 | 0 | 0 | 58.1 |
| mineru |  |  |  | 0 | 0 | 0 | 2.6 |

### paragraph_in_chunk on mixed

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docstruct_paddle | 0.973 | +0.000 [+0.000, +0.000] | level | 78 | 0 | 0 | 4.9 |
| docstruct | 0.973 |  |  | 78 | 0 | 0 | 4.9 |
| pymupdf4llm | 0.910 | +0.063 [+0.011, +0.130] | unclear | 78 | 0 | 0 | 10.1 |
| docling | 0.907 | +0.067 [+0.016, +0.128] | unclear | 78 | 0 | 0 | 7.4 |
| unstructured | 0.813 | +0.161 [+0.091, +0.237] | ahead | 78 | 0 | 0 | 4.4 |
| bare_paddle |  |  |  | 0 | 0 | 0 | 4.0 |
| bare_tesseract |  |  |  | 0 | 0 | 0 | 1.6 |
| ppstructure |  |  |  | 0 | 15 | 0 | 214.6 |
| mineru |  |  |  | 0 | 0 | 0 | 7.7 |

### chunk_words on mixed

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docstruct_paddle | 309.470 | +0.000 [+0.000, +0.000] |  | 87 | 0 | 0 | 4.9 |
| docstruct | 309.470 |  |  | 87 | 0 | 0 | 4.9 |
| pymupdf4llm | 159.261 | +150.209 [+95.330, +206.954] |  | 87 | 0 | 0 | 10.1 |
| docling | 107.828 | +201.642 [+156.593, +252.491] |  | 87 | 0 | 0 | 7.4 |
| unstructured | 65.785 | +243.686 [+199.303, +294.142] |  | 87 | 0 | 0 | 4.4 |
| bare_paddle |  |  |  | 0 | 0 | 0 | 4.0 |
| bare_tesseract |  |  |  | 0 | 0 | 0 | 1.6 |
| ppstructure |  |  |  | 0 | 15 | 0 | 214.6 |
| mineru |  |  |  | 0 | 0 | 0 | 7.7 |

### paragraph_in_chunk on scans_made

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docstruct_paddle | 0.983 | +0.000 [+0.000, +0.000] | level | 85 | 0 | 0 | 4.1 |
| docstruct | 0.983 |  |  | 85 | 0 | 0 | 4.1 |
| docling | 0.940 | +0.043 [+0.019, +0.072] | unclear | 85 | 0 | 0 | 4.3 |
| unstructured | 0.839 | +0.144 [+0.077, +0.206] | ahead | 85 | 0 | 0 | 5.5 |
| pymupdf4llm | 0.654 | +0.328 [+0.226, +0.440] | ahead | 85 | 0 | 0 | 9.9 |
| bare_paddle |  |  |  | 0 | 0 | 0 | 2.0 |
| bare_tesseract |  |  |  | 0 | 0 | 0 | 2.9 |
| ppstructure |  |  |  | 0 | 2 | 0 | 142.7 |
| mineru |  |  |  | 0 | 0 | 0 | 6.1 |

### chunk_words on scans_made

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docstruct_paddle | 249.013 | +0.000 [+0.000, +0.000] |  | 100 | 0 | 0 | 4.1 |
| docstruct | 249.013 |  |  | 100 | 0 | 0 | 4.1 |
| pymupdf4llm | 150.885 | +98.867 [+63.293, +138.294] |  | 98 | 0 | 0 | 9.9 |
| docling | 105.102 | +143.911 [+113.937, +177.614] |  | 100 | 0 | 0 | 4.3 |
| unstructured | 61.254 | +187.758 [+158.644, +221.188] |  | 100 | 0 | 0 | 5.5 |
| bare_paddle |  |  |  | 0 | 0 | 0 | 2.0 |
| bare_tesseract |  |  |  | 0 | 0 | 0 | 2.9 |
| ppstructure |  |  |  | 0 | 2 | 0 | 142.7 |
| mineru |  |  |  | 0 | 0 | 0 | 6.1 |

### paragraph_in_chunk on slides

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.963 | +0.000 [+0.000, +0.000] | level | 27 | 0 | 0 | 3.5 |
| docstruct_paddle | 0.963 | +0.000 [+0.000, +0.000] | level | 27 | 0 | 0 | 2.3 |
| docstruct | 0.963 |  |  | 27 | 0 | 0 | 2.3 |
| pymupdf4llm | 0.926 | +0.037 [+0.000, +0.160] | unclear | 27 | 0 | 0 | 2.0 |
| unstructured | 0.685 | +0.278 [+0.107, +0.500] | ahead | 27 | 0 | 0 | 4.8 |
| bare_paddle |  |  |  | 0 | 0 | 0 | 0.8 |
| bare_tesseract |  |  |  | 0 | 0 | 0 | 0.8 |
| ppstructure |  |  |  | 0 | 0 | 0 | 52.3 |
| mineru |  |  |  | 0 | 0 | 0 | 2.3 |

### chunk_words on slides

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docstruct_paddle | 58.878 | +0.000 [+0.000, +0.000] |  | 52 | 0 | 0 | 2.3 |
| docstruct | 58.878 |  |  | 52 | 0 | 0 | 2.3 |
| pymupdf4llm | 54.673 | +4.205 [-2.613, +12.997] |  | 52 | 0 | 0 | 2.0 |
| docling | 49.686 | +10.268 [+2.510, +18.420] |  | 51 | 0 | 0 | 3.5 |
| unstructured | 38.440 | +21.358 [+9.460, +35.494] |  | 51 | 0 | 0 | 4.8 |
| bare_paddle |  |  |  | 0 | 0 | 0 | 0.8 |
| bare_tesseract |  |  |  | 0 | 0 | 0 | 0.8 |
| ppstructure |  |  |  | 0 | 0 | 0 | 52.3 |
| mineru |  |  |  | 0 | 0 | 0 | 2.3 |

### merged_cells on tables_crops

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.691 | -0.221 [-0.340, -0.110] | behind | 80 | 0 | 0 | 5.7 |
| docstruct_paddle | 0.469 | +0.000 [+0.000, +0.000] | level | 80 | 0 | 0 | 1.7 |
| docstruct | 0.469 |  |  | 80 | 0 | 0 | 1.7 |
| ppstructure | 0.351 | +0.118 [-0.051, +0.293] | unclear | 80 | 0 | 0 | 32.7 |
| mineru | 0.351 | +0.119 [-0.084, +0.326] | unclear | 80 | 0 | 0 | 3.2 |
| unstructured | 0.032 | +0.437 [+0.295, +0.578] | ahead | 80 | 0 | 0 | 2.9 |
| pymupdf4llm | 0.000 | +0.469 [+0.341, +0.601] | ahead | 80 | 0 | 0 | 1.5 |

### found on tables_crops

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docling | 0.981 | -0.087 [-0.150, -0.037] | behind | 160 | 0 | 0 | 5.7 |
| ppstructure | 0.925 | -0.031 [-0.101, +0.038] | unclear | 160 | 0 | 0 | 32.7 |
| docstruct_paddle | 0.894 | +0.000 [+0.000, +0.000] | level | 160 | 0 | 0 | 1.7 |
| docstruct | 0.894 |  |  | 160 | 0 | 0 | 1.7 |
| unstructured | 0.850 | +0.044 [-0.031, +0.124] | unclear | 160 | 0 | 0 | 2.9 |
| mineru | 0.850 | +0.044 [-0.038, +0.126] | unclear | 160 | 0 | 0 | 3.2 |
| pymupdf4llm | 0.681 | +0.212 [+0.099, +0.323] | ahead | 160 | 0 | 0 | 1.5 |

### word_f1 on tables_crops

| system | score | DocStruct minus it | verdict for DocStruct | pages | failed | no language | s per page |
|---|---|---|---|---|---|---|---|
| docstruct_paddle | 0.922 | +0.000 [+0.000, +0.000] | level | 160 | 0 | 0 | 1.7 |
| docstruct | 0.922 |  |  | 160 | 0 | 0 | 1.7 |
| docling | 0.875 | +0.047 [+0.029, +0.066] | ahead | 160 | 0 | 0 | 5.7 |
| mineru | 0.825 | +0.097 [+0.047, +0.154] | ahead | 160 | 0 | 0 | 3.2 |
| ppstructure | 0.808 | +0.114 [+0.081, +0.149] | ahead | 160 | 0 | 0 | 32.7 |
| pymupdf4llm | 0.727 | +0.195 [+0.154, +0.238] | ahead | 160 | 0 | 0 | 1.5 |
| unstructured | 0.698 | +0.224 [+0.184, +0.266] | ahead | 160 | 0 | 0 | 2.9 |

### Characters right, by language

| language | bare_paddle | bare_tesseract | docling_tesseract | docstruct | docstruct_paddle | docstruct_tesseract | easyocr | ppstructure | pymupdf4llm | unstructured |
|---|---|---|---|---|---|---|---|---|---|---|
| Assamese | - | 0.875 | 0.864 | 0.870 | - | 0.870 | 0.808 | - | 0.763 | 0.836 |
| Bengali | - | 0.848 | 0.803 | 0.801 | - | 0.801 | 0.783 | - | 0.729 | 0.800 |
| English | 0.977 | 0.697 | 0.779 | 0.996 | 0.996 | 0.660 | 0.870 | 0.928 | 0.732 | 0.771 |
| Gujarati | - | 0.791 | 0.720 | 0.786 | - | 0.786 | - | - | 0.713 | 0.745 |
| Hindi | 0.466 | 0.826 | 0.841 | 0.755 | 0.462 | 0.755 | 0.829 | 0.702 | 0.805 | 0.791 |
| Kannada | - | 0.815 | 0.853 | 0.820 | - | 0.820 | 0.795 | - | 0.759 | 0.795 |
| Malayalam | - | 0.818 | 0.833 | 0.808 | - | 0.808 | - | - | 0.746 | 0.816 |
| Marathi | 0.454 | 0.703 | 0.655 | 0.699 | 0.466 | 0.699 | 0.827 | 0.609 | 0.540 | 0.718 |
| Nepali | 0.336 | 0.985 | 0.985 | 0.984 | 0.319 | 0.984 | 0.914 | 0.599 | 0.972 | 0.952 |
| Odia | - | 0.728 | 0.305 | 0.705 | - | 0.705 | - | - | 0.663 | 0.696 |
| Punjabi | - | 0.724 | 0.707 | 0.698 | - | 0.698 | - | - | 0.589 | 0.663 |
| Sanskrit | 0.342 | 0.451 | 0.521 | 0.433 | 0.361 | 0.433 | - | 0.527 | 0.242 | 0.591 |
| Tamil | 0.792 | 0.747 | 0.723 | 0.792 | 0.792 | 0.732 | - | 0.794 | 0.729 | 0.730 |
| Telugu | 0.749 | 0.823 | 0.839 | 0.751 | 0.751 | 0.819 | 0.808 | 0.698 | 0.648 | 0.811 |
| Urdu | - | 0.230 | 0.287 | 0.221 | - | 0.221 | 0.647 | 0.088 | 0.203 | 0.215 |
