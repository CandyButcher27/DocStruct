# Scoring choices on two benchmarks: 7 chunkers

## OHR-Bench, all: 3558 questions, 95 documents

| chunker | words in top 5 | page mrr | page top5 | page 500 | page 2000 | span mrr | span top5 | span 500 | span 2000 | region mrr | region top5 | region 500 | region 2000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| docling | 638 | 0.798 (1) | 0.918 (2) | 0.905 (2) | 0.968 (3) | 0.691 (7) | 0.778 (7) | 0.769 (3) | 0.821 (6) | 0.643 (3) | 0.739 (7) | 0.728 (3) | 0.783 (5) |
| docstruct | 1804 | 0.757 (3) | 0.905 (3) | 0.682 (5) | 0.904 (5) | 0.791 (2) | 0.900 (2) | 0.720 (5) | 0.909 (1) | 0.716 (2) | 0.856 (2) | 0.641 (4) | 0.855 (1) |
| langchain | 684 | 0.756 (4) | 0.888 (4) | 0.883 (3) | 0.973 (2) | 0.714 (5) | 0.818 (6) | 0.812 (2) | 0.899 (2) | 0.637 (4) | 0.748 (5) | 0.730 (2) | 0.812 (4) |
| llamaindex | 1569 | 0.729 (5) | 0.882 (5) | 0.750 (4) | 0.939 (4) | 0.723 (4) | 0.823 (4) | 0.735 (4) | 0.872 (5) | 0.623 (6) | 0.741 (6) | 0.614 (5) | 0.770 (6) |
| llamaindex_semantic | 3910 | 0.652 (7) | 0.862 (6) | 0.378 (7) | 0.683 (7) | 0.733 (3) | 0.874 (3) | 0.426 (7) | 0.762 (7) | 0.616 (7) | 0.780 (3) | 0.336 (7) | 0.625 (7) |
| pymupdf4llm | 2588 | 0.671 (6) | 0.841 (7) | 0.536 (6) | 0.806 (6) | 0.814 (1) | 0.911 (1) | 0.680 (6) | 0.896 (4) | 0.721 (1) | 0.857 (1) | 0.588 (6) | 0.827 (3) |
| unstructured | 570 | 0.796 (2) | 0.921 (1) | 0.917 (1) | 0.982 (1) | 0.708 (6) | 0.822 (5) | 0.820 (1) | 0.898 (3) | 0.633 (5) | 0.753 (4) | 0.750 (1) | 0.835 (2) |

| choice | tau | noise | swaps | clear reversals |
|---|---|---|---|---|
| markup, span | 0.43 [0.24, 0.71] | 0.86 | 6 | 1 docling>pymupdf4llm |
| markup, region | 0.71 [0.52, 0.81] | 0.90 | 3 | 1 docling>pymupdf4llm |
| metric, span | 0.90 [0.62, 1.00] | 0.87 | 1 | 0  |
| length 500, span | -0.52 [-0.62, -0.24] | 0.88 | 16 | 12 docstruct>docling llamaindex>docling llamaindex_semantic>docling pymupdf4llm>docling docstruct>langchain docstruct>unstructured llamaindex_semantic>langchain pymupdf4llm>langchain llamaindex_semantic>llamaindex pymupdf4llm>llamaindex llamaindex_semantic>unstructured pymupdf4llm>unstructured |
| length 2000, span | 0.05 [-0.05, 0.52] | 0.88 | 10 | 4 llamaindex_semantic>docling llamaindex_semantic>langchain llamaindex_semantic>llamaindex llamaindex_semantic>unstructured |
| length 500, page | 0.71 [0.43, 0.81] | 0.91 | 3 | 0  |
| length 2000, page | 0.62 [0.33, 0.71] | 0.91 | 4 | 0  |
| length 500, region | -0.24 [-0.52, 0.14] | 0.75 | 13 | 8 docstruct>docling pymupdf4llm>docling docstruct>langchain docstruct>unstructured llamaindex_semantic>langchain pymupdf4llm>langchain llamaindex_semantic>llamaindex pymupdf4llm>unstructured |
| length 2000, region | 0.33 [0.05, 0.62] | 0.75 | 7 | 2 llamaindex_semantic>langchain llamaindex_semantic>llamaindex |
| rule page/span | 0.24 [0.05, 0.43] | 0.99 | 8 | 5 docling>docstruct docling>llamaindex docling>pymupdf4llm llamaindex>docstruct llamaindex>pymupdf4llm |
| rule page/region | 0.33 [0.14, 0.43] | 0.99 | 7 | 4 docling>docstruct docling>pymupdf4llm llamaindex>docstruct llamaindex>pymupdf4llm |
| rule span/region | 0.71 [0.62, 1.00] | 0.85 | 3 | 0  |

## OHR-Bench, table: 847 questions, 48 documents

| choice | tau | noise | swaps | clear reversals |
|---|---|---|---|---|
| markup, span | 0.52 [0.14, 0.62] | 0.88 | 5 | 1 llamaindex_semantic>pymupdf4llm |
| markup, region | 0.62 [0.43, 0.81] | 0.98 | 4 | 2 docling>pymupdf4llm llamaindex_semantic>pymupdf4llm |
| metric, span | 0.90 [0.71, 1.00] | 0.84 | 1 | 0  |
| length 500, span | -0.14 [-0.24, 0.14] | 0.92 | 12 | 7 docstruct>langchain llamaindex_semantic>langchain pymupdf4llm>langchain llamaindex_semantic>llamaindex pymupdf4llm>llamaindex llamaindex_semantic>unstructured pymupdf4llm>unstructured |
| length 2000, span | 0.05 [-0.05, 0.43] | 0.92 | 10 | 3 llamaindex_semantic>langchain pymupdf4llm>langchain llamaindex_semantic>llamaindex |
| length 500, page | 0.24 [-0.05, 0.67] | 0.72 | 8 | 0  |
| length 2000, page | 0.14 [-0.05, 0.62] | 0.72 | 9 | 0  |
| length 500, region | 0.24 [-0.10, 0.33] | 0.88 | 8 | 5 llamaindex_semantic>langchain pymupdf4llm>langchain llamaindex_semantic>llamaindex llamaindex_semantic>unstructured pymupdf4llm>unstructured |
| length 2000, region | 0.52 [0.05, 0.62] | 0.88 | 5 | 2 llamaindex_semantic>langchain llamaindex_semantic>llamaindex |
| rule page/span | 0.14 [-0.14, 0.24] | 0.92 | 9 | 6 docling>docstruct docling>llamaindex docling>llamaindex_semantic docling>pymupdf4llm unstructured>docstruct unstructured>llamaindex |
| rule page/region | -0.05 [-0.24, 0.24] | 0.92 | 11 | 5 docling>docstruct docling>llamaindex docling>llamaindex_semantic docling>pymupdf4llm unstructured>docstruct |
| rule span/region | 0.81 [0.62, 1.00] | 0.95 | 2 | 0  |

## OHR-Bench, text: 2666 questions, 95 documents

| choice | tau | noise | swaps | clear reversals |
|---|---|---|---|---|
| markup, span | 1.00 [0.81, 1.00] | 0.94 | 0 | 0  |
| markup, region | 1.00 [0.81, 1.00] | 0.94 | 0 | 0  |
| metric, span | 0.76 [0.33, 1.00] | 0.83 | 2 | 0  |
| length 500, span | -0.10 [-0.43, 0.05] | 0.84 | 11 | 9 docstruct>docling pymupdf4llm>docling docstruct>langchain docstruct>unstructured llamaindex_semantic>langchain pymupdf4llm>langchain llamaindex_semantic>llamaindex pymupdf4llm>llamaindex pymupdf4llm>unstructured |
| length 2000, span | 0.29 [-0.14, 0.43] | 0.84 | 7 | 4 docstruct>unstructured llamaindex_semantic>langchain llamaindex_semantic>llamaindex pymupdf4llm>unstructured |
| length 500, page | 0.81 [0.52, 0.90] | 0.89 | 2 | 0  |
| length 2000, page | 0.71 [0.43, 0.90] | 0.89 | 3 | 0  |
| length 500, region | 0.05 [-0.14, 0.24] | 0.92 | 10 | 7 docstruct>docling pymupdf4llm>docling docstruct>langchain docstruct>unstructured pymupdf4llm>langchain llamaindex_semantic>llamaindex pymupdf4llm>unstructured |
| length 2000, region | 0.33 [0.05, 0.52] | 0.92 | 7 | 4 docstruct>docling pymupdf4llm>docling llamaindex_semantic>llamaindex pymupdf4llm>unstructured |
| rule page/span | 0.52 [0.33, 0.71] | 0.97 | 5 | 2 llamaindex>docstruct llamaindex>pymupdf4llm |
| rule page/region | 0.43 [0.33, 0.62] | 0.97 | 6 | 3 unstructured>docling llamaindex>docstruct llamaindex>pymupdf4llm |
| rule span/region | 0.90 [0.52, 0.90] | 0.94 | 1 | 1 unstructured>docling |

## FinanceBench, all: 189 questions, 84 documents

| chunker | words in top 5 | page mrr | page top5 | page 500 | page 2000 | span mrr | span top5 | span 500 | span 2000 | region mrr | region top5 | region 500 | region 2000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| docling | 643 | 0.180 (7) | 0.265 (7) | 0.246 (3) | 0.407 (5) | 0.107 (7) | 0.153 (7) | 0.147 (6) | 0.211 (7) | 0.109 (7) | 0.127 (7) | 0.129 (6) | 0.227 (7) |
| docstruct | 1897 | 0.260 (2) | 0.439 (2) | 0.205 (5) | 0.447 (4) | 0.207 (3) | 0.370 (3) | 0.153 (5) | 0.409 (2) | 0.180 (4) | 0.339 (2) | 0.142 (5) | 0.376 (3) |
| langchain | 692 | 0.221 (4) | 0.328 (4) | 0.289 (2) | 0.579 (1) | 0.192 (5) | 0.302 (5) | 0.258 (1) | 0.460 (1) | 0.184 (3) | 0.291 (4) | 0.244 (2) | 0.497 (1) |
| llamaindex | 1538 | 0.258 (3) | 0.423 (3) | 0.220 (4) | 0.497 (3) | 0.193 (4) | 0.312 (4) | 0.173 (3) | 0.354 (5) | 0.174 (5) | 0.280 (5) | 0.143 (4) | 0.328 (4) |
| llamaindex_semantic | 5279 | 0.301 (1) | 0.487 (1) | 0.093 (7) | 0.287 (6) | 0.407 (1) | 0.614 (1) | 0.126 (7) | 0.384 (3) | 0.320 (1) | 0.503 (1) | 0.098 (7) | 0.289 (6) |
| pymupdf4llm | 2782 | 0.181 (6) | 0.280 (6) | 0.125 (6) | 0.251 (7) | 0.279 (2) | 0.397 (2) | 0.206 (2) | 0.362 (4) | 0.219 (2) | 0.323 (3) | 0.160 (3) | 0.293 (5) |
| unstructured | 505 | 0.196 (5) | 0.323 (5) | 0.326 (1) | 0.533 (2) | 0.109 (6) | 0.169 (6) | 0.160 (4) | 0.254 (6) | 0.166 (6) | 0.280 (5) | 0.252 (1) | 0.464 (2) |

| choice | tau | noise | swaps | clear reversals |
|---|---|---|---|---|
| markup, span | 0.71 [0.52, 0.90] | 0.87 | 3 | 0  |
| markup, region | 0.81 [0.62, 0.95] | 0.94 | 2 | 0  |
| metric, span | 1.00 [0.71, 1.00] | 0.86 | 0 | 0  |
| length 500, span | -0.05 [-0.33, 0.33] | 0.91 | 11 | 3 llamaindex_semantic>langchain llamaindex_semantic>llamaindex llamaindex_semantic>pymupdf4llm |
| length 2000, span | 0.43 [0.14, 0.71] | 0.91 | 6 | 1 pymupdf4llm>langchain |
| length 500, page | -0.43 [-0.43, 0.00] | 0.85 | 15 | 7 llamaindex_semantic>docling docstruct>langchain docstruct>unstructured llamaindex>langchain llamaindex_semantic>langchain llamaindex>unstructured llamaindex_semantic>unstructured |
| length 2000, page | -0.05 [-0.24, 0.29] | 0.85 | 11 | 6 llamaindex_semantic>docling docstruct>langchain docstruct>unstructured llamaindex>langchain llamaindex_semantic>langchain llamaindex_semantic>unstructured |
| length 500, region | -0.29 [-0.52, 0.14] | 0.78 | 13 | 4 llamaindex_semantic>docstruct llamaindex_semantic>langchain llamaindex_semantic>pymupdf4llm llamaindex_semantic>unstructured |
| length 2000, region | 0.00 [-0.24, 0.33] | 0.78 | 10 | 3 llamaindex_semantic>docstruct llamaindex_semantic>langchain llamaindex_semantic>unstructured |
| rule page/span | 0.14 [-0.24, 0.43] | 0.93 | 9 | 5 docling>llamaindex_semantic docling>pymupdf4llm unstructured>docstruct unstructured>llamaindex_semantic unstructured>pymupdf4llm |
| rule page/region | 0.62 [0.33, 0.81] | 0.93 | 4 | 2 docling>llamaindex_semantic docling>pymupdf4llm |
| rule span/region | 0.33 [0.14, 0.62] | 0.85 | 7 | 4 docstruct>unstructured llamaindex>unstructured llamaindex_semantic>unstructured pymupdf4llm>unstructured |

## FinanceBench, table: 134 questions, 74 documents

| choice | tau | noise | swaps | clear reversals |
|---|---|---|---|---|
| markup, span | 0.90 [0.62, 0.90] | 0.89 | 1 | 1 unstructured>pymupdf4llm |
| markup, region | 0.81 [0.71, 0.90] | 0.96 | 2 | 1 docling>pymupdf4llm |
| metric, span | 0.90 [0.57, 1.00] | 0.84 | 1 | 0  |
| length 500, span | 0.14 [-0.05, 0.52] | 0.91 | 9 | 1 llamaindex_semantic>langchain |
| length 2000, span | 0.52 [0.19, 0.62] | 0.91 | 5 | 1 llamaindex_semantic>langchain |
| length 500, page | -0.24 [-0.43, 0.14] | 0.84 | 13 | 5 llamaindex_semantic>docling docstruct>unstructured llamaindex_semantic>langchain llamaindex>unstructured llamaindex_semantic>unstructured |
| length 2000, page | -0.05 [-0.29, 0.38] | 0.84 | 11 | 4 llamaindex_semantic>docling docstruct>langchain llamaindex_semantic>langchain llamaindex_semantic>unstructured |
| length 500, region | 0.10 [-0.14, 0.38] | 0.82 | 9 | 3 llamaindex_semantic>docstruct llamaindex_semantic>langchain llamaindex_semantic>unstructured |
| length 2000, region | 0.19 [-0.05, 0.43] | 0.82 | 8 | 3 llamaindex_semantic>docstruct llamaindex_semantic>langchain llamaindex_semantic>unstructured |
| rule page/span | 0.24 [0.05, 0.52] | 0.88 | 8 | 4 docling>llamaindex_semantic docling>pymupdf4llm unstructured>llamaindex_semantic unstructured>pymupdf4llm |
| rule page/region | 0.62 [0.43, 0.81] | 0.88 | 4 | 2 docling>llamaindex_semantic docling>pymupdf4llm |
| rule span/region | 0.43 [0.24, 0.62] | 0.89 | 6 | 3 llamaindex>unstructured llamaindex_semantic>unstructured pymupdf4llm>unstructured |

## FinanceBench, text: 55 questions, 28 documents

| choice | tau | noise | swaps | clear reversals |
|---|---|---|---|---|
| markup, span | 0.95 [0.62, 1.00] | 0.41 | 0 | 0  |
| markup, region | 0.86 [0.67, 1.00] | 0.36 | 1 | 0  |
| metric, span | 0.95 [0.62, 1.00] | 0.83 | 0 | 0  |
| length 500, span | -0.38 [-0.57, 0.19] | 0.87 | 14 | 2 llamaindex_semantic>docling llamaindex_semantic>langchain |
| length 2000, span | 0.57 [-0.05, 0.90] | 0.87 | 4 | 0  |
| length 500, page | -0.19 [-0.52, 0.14] | 0.68 | 12 | 3 llamaindex_semantic>docling llamaindex_semantic>langchain llamaindex_semantic>unstructured |
| length 2000, page | 0.00 [-0.52, 0.38] | 0.68 | 10 | 0  |
| length 500, region | -0.38 [-0.67, 0.19] | 0.79 | 14 | 2 llamaindex_semantic>langchain llamaindex_semantic>pymupdf4llm |
| length 2000, region | 0.10 [-0.57, 0.71] | 0.79 | 9 | 0  |
| rule page/span | -0.71 [-0.71, 0.24] | 0.74 | 18 | 0  |
| rule page/region | 0.38 [-0.29, 0.86] | 0.74 | 6 | 0  |
| rule span/region | -0.10 [-0.38, 0.86] | 0.49 | 11 | 0  |
