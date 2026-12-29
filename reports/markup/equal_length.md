# Chunkers at equal text length

8 chunkers, 3558 questions, 95 documents. Share of questions whose evidence is in the first N words retrieved (place). `both` strips markup from the evidence and the chunks.

Questions where the retrieved pool holds fewer words than the budget:

| chunker | 500 | 1,000 | 2,000 |
|---|---|---|---|
| docling | 0.2% | 1.2% | 6.9% |
| docstruct | 0.1% | 1.2% | 4.0% |
| langchain | 0.1% | 1.2% | 8.9% |
| llamaindex | 0.1% | 1.0% | 5.5% |
| llamaindex_semantic | 0.1% | 1.2% | 5.4% |
| lumberchunker | 0.1% | 1.2% | 4.0% |
| pymupdf4llm | 0.1% | 1.2% | 4.0% |
| unstructured | 0.2% | 1.2% | 9.4% |

## all, 500 words: 3558 questions, 95 documents

| chunker | page | span_raw | span_both | region_raw | region_both |
|---|---|---|---|---|---|
| docling | 0.905 (2) | 0.738 (3) | 0.769 (4) | 0.708 (3) | 0.728 (4) |
| docstruct | 0.682 (6) | 0.642 (6) | 0.720 (6) | 0.603 (5) | 0.641 (5) |
| langchain | 0.883 (3) | 0.714 (4) | 0.812 (3) | 0.688 (4) | 0.730 (3) |
| llamaindex | 0.750 (5) | 0.652 (5) | 0.735 (5) | 0.578 (6) | 0.614 (6) |
| llamaindex_semantic | 0.378 (8) | 0.378 (8) | 0.426 (8) | 0.312 (8) | 0.336 (8) |
| lumberchunker | 0.839 (4) | 0.751 (2) | 0.841 (1) | 0.747 (1) | 0.791 (1) |
| pymupdf4llm | 0.536 (7) | 0.588 (7) | 0.680 (7) | 0.493 (7) | 0.588 (7) |
| unstructured | 0.917 (1) | 0.751 (1) | 0.820 (2) | 0.708 (2) | 0.750 (2) |

- span_raw against span_both: Kendall tau 0.86 [0.71, 0.93], 2 of 28 pairs swap: docling/langchain, lumberchunker/unstructured
- region_raw against region_both: Kendall tau 0.93 [0.86, 1.00], 1 of 28 pairs swap: docling/langchain
- page against span_both: Kendall tau 0.71 [0.57, 0.71], 4 of 28 pairs swap: docling/langchain, docling/lumberchunker, langchain/lumberchunker, lumberchunker/unstructured
- page against region_both: Kendall tau 0.64 [0.57, 0.71], 5 of 28 pairs swap: docling/langchain, docling/lumberchunker, docstruct/llamaindex, langchain/lumberchunker, lumberchunker/unstructured
- span_both against region_both: Kendall tau 0.93 [0.79, 1.00], 1 of 28 pairs swap: docstruct/llamaindex
- DocStruct minus each, span_both: docling -0.049 [-0.083, -0.017]; langchain -0.092 [-0.125, -0.059]; llamaindex -0.015 [-0.045, +0.014]; llamaindex_semantic +0.294 [+0.261, +0.328]; lumberchunker -0.120 [-0.139, -0.103]; pymupdf4llm +0.040 [+0.016, +0.064]; unstructured -0.099 [-0.125, -0.076]
- DocStruct minus each, region_both: docling -0.087 [-0.131, -0.044]; langchain -0.089 [-0.141, -0.035]; llamaindex +0.027 [-0.017, +0.071]; llamaindex_semantic +0.306 [+0.272, +0.339]; lumberchunker -0.149 [-0.170, -0.129]; pymupdf4llm +0.054 [+0.026, +0.082]; unstructured -0.109 [-0.139, -0.078]
- raw: any two rules disagree 26.5%, only the page rule says found 12.7%
- both: any two rules disagree 20.6%, only the page rule says found 8.1%

## all, 1,000 words: 3558 questions, 95 documents

| chunker | page | span_raw | span_both | region_raw | region_both |
|---|---|---|---|---|---|
| docling | 0.941 (3) | 0.764 (3) | 0.799 (7) | 0.737 (3) | 0.758 (5) |
| docstruct | 0.818 (6) | 0.758 (4) | 0.847 (4) | 0.726 (5) | 0.770 (4) |
| langchain | 0.942 (2) | 0.751 (5) | 0.861 (3) | 0.727 (4) | 0.775 (3) |
| llamaindex | 0.870 (5) | 0.721 (6) | 0.818 (6) | 0.667 (6) | 0.711 (7) |
| llamaindex_semantic | 0.526 (8) | 0.528 (8) | 0.598 (8) | 0.443 (8) | 0.478 (8) |
| lumberchunker | 0.913 (4) | 0.793 (1) | 0.895 (1) | 0.807 (1) | 0.855 (1) |
| pymupdf4llm | 0.690 (7) | 0.712 (7) | 0.830 (5) | 0.612 (7) | 0.732 (6) |
| unstructured | 0.961 (1) | 0.789 (2) | 0.872 (2) | 0.755 (2) | 0.803 (2) |

- span_raw against span_both: Kendall tau 0.57 [0.50, 0.79], 6 of 28 pairs swap: docling/docstruct, docling/langchain, docling/llamaindex, docling/pymupdf4llm, docstruct/langchain, llamaindex/pymupdf4llm
- region_raw against region_both: Kendall tau 0.79 [0.71, 1.00], 3 of 28 pairs swap: docling/docstruct, docling/langchain, llamaindex/pymupdf4llm
- page against span_both: Kendall tau 0.43 [0.29, 0.50], 8 of 28 pairs swap: docling/docstruct, docling/llamaindex, docling/lumberchunker, docling/pymupdf4llm, docstruct/llamaindex, langchain/lumberchunker, llamaindex/pymupdf4llm, lumberchunker/unstructured
- page against region_both: Kendall tau 0.57 [0.36, 0.64], 6 of 28 pairs swap: docling/docstruct, docling/lumberchunker, docstruct/llamaindex, langchain/lumberchunker, llamaindex/pymupdf4llm, lumberchunker/unstructured
- span_both against region_both: Kendall tau 0.86 [0.64, 0.93], 2 of 28 pairs swap: docling/llamaindex, docling/pymupdf4llm
- DocStruct minus each, span_both: docling +0.048 [+0.023, +0.073]; langchain -0.014 [-0.038, +0.013]; llamaindex +0.029 [+0.007, +0.051]; llamaindex_semantic +0.249 [+0.216, +0.282]; lumberchunker -0.048 [-0.063, -0.035]; pymupdf4llm +0.016 [+0.001, +0.033]; unstructured -0.025 [-0.040, -0.011]
- DocStruct minus each, region_both: docling +0.012 [-0.025, +0.048]; langchain -0.005 [-0.055, +0.048]; llamaindex +0.059 [+0.015, +0.104]; llamaindex_semantic +0.293 [+0.256, +0.328]; lumberchunker -0.085 [-0.100, -0.069]; pymupdf4llm +0.038 [+0.017, +0.059]; unstructured -0.033 [-0.055, -0.010]
- raw: any two rules disagree 26.0%, only the page rule says found 13.1%
- both: any two rules disagree 18.7%, only the page rule says found 7.8%

## all, 2,000 words: 3558 questions, 95 documents

| chunker | page | span_raw | span_both | region_raw | region_both |
|---|---|---|---|---|---|
| docling | 0.968 (3) | 0.782 (4) | 0.821 (7) | 0.758 (5) | 0.783 (6) |
| docstruct | 0.904 (6) | 0.807 (3) | 0.909 (2) | 0.807 (2) | 0.855 (2) |
| langchain | 0.973 (2) | 0.778 (5) | 0.899 (3) | 0.759 (4) | 0.812 (5) |
| llamaindex | 0.939 (5) | 0.764 (6) | 0.872 (6) | 0.722 (6) | 0.770 (7) |
| llamaindex_semantic | 0.683 (8) | 0.668 (8) | 0.762 (8) | 0.579 (8) | 0.625 (8) |
| lumberchunker | 0.960 (4) | 0.824 (1) | 0.934 (1) | 0.852 (1) | 0.903 (1) |
| pymupdf4llm | 0.806 (7) | 0.757 (7) | 0.896 (5) | 0.682 (7) | 0.827 (4) |
| unstructured | 0.982 (1) | 0.808 (2) | 0.898 (4) | 0.783 (3) | 0.835 (3) |

- span_raw against span_both: Kendall tau 0.57 [0.43, 0.79], 6 of 28 pairs swap: docling/langchain, docling/llamaindex, docling/pymupdf4llm, docstruct/unstructured, langchain/unstructured, llamaindex/pymupdf4llm
- region_raw against region_both: Kendall tau 0.79 [0.64, 0.86], 3 of 28 pairs swap: docling/pymupdf4llm, langchain/pymupdf4llm, llamaindex/pymupdf4llm
- page against span_both: Kendall tau 0.21 [0.07, 0.36], 11 of 28 pairs swap: docling/docstruct, docling/llamaindex, docling/lumberchunker, docling/pymupdf4llm, docstruct/langchain, docstruct/llamaindex, docstruct/unstructured, langchain/lumberchunker, langchain/unstructured, llamaindex/pymupdf4llm, lumberchunker/unstructured
- page against region_both: Kendall tau 0.29 [0.14, 0.36], 10 of 28 pairs swap: docling/docstruct, docling/lumberchunker, docling/pymupdf4llm, docstruct/langchain, docstruct/llamaindex, docstruct/unstructured, langchain/lumberchunker, langchain/pymupdf4llm, llamaindex/pymupdf4llm, lumberchunker/unstructured
- span_both against region_both: Kendall tau 0.79 [0.71, 1.00], 3 of 28 pairs swap: docling/llamaindex, langchain/pymupdf4llm, langchain/unstructured
- DocStruct minus each, span_both: docling +0.088 [+0.060, +0.117]; langchain +0.010 [-0.012, +0.035]; llamaindex +0.037 [+0.018, +0.058]; llamaindex_semantic +0.147 [+0.118, +0.180]; lumberchunker -0.025 [-0.035, -0.015]; pymupdf4llm +0.013 [+0.001, +0.026]; unstructured +0.011 [-0.001, +0.022]
- DocStruct minus each, region_both: docling +0.072 [+0.034, +0.110]; langchain +0.043 [-0.009, +0.097]; llamaindex +0.085 [+0.039, +0.135]; llamaindex_semantic +0.230 [+0.189, +0.269]; lumberchunker -0.048 [-0.062, -0.035]; pymupdf4llm +0.028 [+0.011, +0.045]; unstructured +0.020 [-0.000, +0.042]
- raw: any two rules disagree 25.2%, only the page rule says found 13.2%
- both: any two rules disagree 16.5%, only the page rule says found 7.1%

## table, 500 words: 847 questions, 48 documents

| chunker | page | span_raw | span_both | region_raw | region_both |
|---|---|---|---|---|---|
| docling | 0.813 (2) | 0.216 (6) | 0.346 (7) | 0.200 (6) | 0.260 (8) |
| docstruct | 0.679 (6) | 0.291 (2) | 0.598 (3) | 0.414 (2) | 0.547 (3) |
| langchain | 0.786 (3) | 0.272 (4) | 0.654 (2) | 0.402 (3) | 0.553 (2) |
| llamaindex | 0.682 (5) | 0.270 (5) | 0.577 (4) | 0.355 (4) | 0.485 (4) |
| llamaindex_semantic | 0.340 (8) | 0.163 (7) | 0.335 (8) | 0.189 (7) | 0.277 (7) |
| lumberchunker | 0.766 (4) | 0.336 (1) | 0.700 (1) | 0.491 (1) | 0.651 (1) |
| pymupdf4llm | 0.385 (7) | 0.139 (8) | 0.468 (6) | 0.091 (8) | 0.397 (6) |
| unstructured | 0.836 (1) | 0.279 (3) | 0.552 (5) | 0.329 (5) | 0.480 (5) |

- span_raw against span_both: Kendall tau 0.64 [0.50, 0.79], 5 of 28 pairs swap: docling/pymupdf4llm, docstruct/langchain, langchain/unstructured, llamaindex/unstructured, llamaindex_semantic/pymupdf4llm
- region_raw against region_both: Kendall tau 0.71 [0.64, 0.86], 4 of 28 pairs swap: docling/llamaindex_semantic, docling/pymupdf4llm, docstruct/langchain, llamaindex_semantic/pymupdf4llm
- page against span_both: Kendall tau 0.21 [0.07, 0.43], 11 of 28 pairs swap: docling/docstruct, docling/langchain, docling/llamaindex, docling/lumberchunker, docling/pymupdf4llm, docstruct/llamaindex, docstruct/unstructured, langchain/lumberchunker, langchain/unstructured, llamaindex/unstructured, lumberchunker/unstructured
- page against region_both: Kendall tau 0.14 [0.00, 0.36], 12 of 28 pairs swap: docling/docstruct, docling/langchain, docling/llamaindex, docling/llamaindex_semantic, docling/lumberchunker, docling/pymupdf4llm, docstruct/llamaindex, docstruct/unstructured, langchain/lumberchunker, langchain/unstructured, llamaindex/unstructured, lumberchunker/unstructured
- span_both against region_both: Kendall tau 0.93 [0.79, 1.00], 1 of 28 pairs swap: docling/llamaindex_semantic
- DocStruct minus each, span_both: docling +0.252 [+0.204, +0.299]; langchain -0.056 [-0.106, -0.005]; llamaindex +0.021 [-0.025, +0.065]; llamaindex_semantic +0.262 [+0.200, +0.320]; lumberchunker -0.102 [-0.144, -0.067]; pymupdf4llm +0.130 [+0.078, +0.181]; unstructured +0.046 [-0.009, +0.100]
- DocStruct minus each, region_both: docling +0.286 [+0.227, +0.342]; langchain -0.006 [-0.064, +0.052]; llamaindex +0.062 [+0.012, +0.119]; llamaindex_semantic +0.270 [+0.210, +0.326]; lumberchunker -0.104 [-0.144, -0.070]; pymupdf4llm +0.149 [+0.096, +0.206]; unstructured +0.067 [+0.018, +0.119]
- raw: any two rules disagree 54.9%, only the page rule says found 36.1%
- both: any two rules disagree 31.8%, only the page rule says found 19.2%

## table, 1,000 words: 847 questions, 48 documents

| chunker | page | span_raw | span_both | region_raw | region_both |
|---|---|---|---|---|---|
| docling | 0.875 (3) | 0.232 (7) | 0.372 (8) | 0.212 (7) | 0.275 (8) |
| docstruct | 0.784 (6) | 0.338 (2) | 0.689 (3) | 0.483 (2) | 0.631 (2) |
| langchain | 0.884 (2) | 0.306 (5) | 0.738 (2) | 0.452 (3) | 0.625 (3) |
| llamaindex | 0.806 (5) | 0.314 (4) | 0.681 (4) | 0.419 (4) | 0.579 (4) |
| llamaindex_semantic | 0.490 (8) | 0.237 (6) | 0.489 (7) | 0.276 (6) | 0.403 (7) |
| lumberchunker | 0.856 (4) | 0.361 (1) | 0.769 (1) | 0.545 (1) | 0.716 (1) |
| pymupdf4llm | 0.521 (7) | 0.187 (8) | 0.609 (6) | 0.124 (8) | 0.528 (6) |
| unstructured | 0.921 (1) | 0.314 (3) | 0.642 (5) | 0.388 (5) | 0.562 (5) |

- span_raw against span_both: Kendall tau 0.57 [0.43, 0.79], 6 of 28 pairs swap: docling/pymupdf4llm, docstruct/langchain, langchain/llamaindex, langchain/unstructured, llamaindex/unstructured, llamaindex_semantic/pymupdf4llm
- region_raw against region_both: Kendall tau 0.86 [0.64, 0.86], 2 of 28 pairs swap: docling/pymupdf4llm, llamaindex_semantic/pymupdf4llm
- page against span_both: Kendall tau 0.21 [0.07, 0.36], 11 of 28 pairs swap: docling/docstruct, docling/llamaindex, docling/llamaindex_semantic, docling/lumberchunker, docling/pymupdf4llm, docstruct/llamaindex, docstruct/unstructured, langchain/lumberchunker, langchain/unstructured, llamaindex/unstructured, lumberchunker/unstructured
- page against region_both: Kendall tau 0.14 [0.00, 0.36], 12 of 28 pairs swap: docling/docstruct, docling/llamaindex, docling/llamaindex_semantic, docling/lumberchunker, docling/pymupdf4llm, docstruct/langchain, docstruct/llamaindex, docstruct/unstructured, langchain/lumberchunker, langchain/unstructured, llamaindex/unstructured, lumberchunker/unstructured
- span_both against region_both: Kendall tau 0.93 [0.71, 1.00], 1 of 28 pairs swap: docstruct/langchain
- DocStruct minus each, span_both: docling +0.317 [+0.275, +0.358]; langchain -0.049 [-0.092, -0.002]; llamaindex +0.008 [-0.032, +0.049]; llamaindex_semantic +0.200 [+0.140, +0.255]; lumberchunker -0.080 [-0.123, -0.042]; pymupdf4llm +0.080 [+0.030, +0.128]; unstructured +0.047 [+0.005, +0.088]
- DocStruct minus each, region_both: docling +0.356 [+0.302, +0.409]; langchain +0.006 [-0.046, +0.067]; llamaindex +0.052 [-0.004, +0.118]; llamaindex_semantic +0.228 [+0.172, +0.285]; lumberchunker -0.085 [-0.126, -0.047]; pymupdf4llm +0.103 [+0.052, +0.157]; unstructured +0.069 [+0.031, +0.112]
- raw: any two rules disagree 60.1%, only the page rule says found 39.0%
- both: any two rules disagree 32.2%, only the page rule says found 19.4%

## table, 2,000 words: 847 questions, 48 documents

| chunker | page | span_raw | span_both | region_raw | region_both |
|---|---|---|---|---|---|
| docling | 0.927 (4) | 0.247 (7) | 0.402 (8) | 0.220 (7) | 0.294 (8) |
| docstruct | 0.876 (6) | 0.382 (2) | 0.782 (3) | 0.557 (2) | 0.722 (2) |
| langchain | 0.938 (2) | 0.335 (4) | 0.809 (2) | 0.504 (3) | 0.696 (3) |
| llamaindex | 0.891 (5) | 0.351 (3) | 0.765 (4) | 0.476 (4) | 0.650 (5) |
| llamaindex_semantic | 0.644 (8) | 0.311 (6) | 0.647 (7) | 0.372 (6) | 0.537 (7) |
| lumberchunker | 0.930 (3) | 0.391 (1) | 0.836 (1) | 0.597 (1) | 0.785 (1) |
| pymupdf4llm | 0.654 (7) | 0.222 (8) | 0.731 (5) | 0.148 (8) | 0.652 (4) |
| unstructured | 0.954 (1) | 0.329 (5) | 0.692 (6) | 0.417 (5) | 0.606 (6) |

- span_raw against span_both: Kendall tau 0.64 [0.36, 0.71], 5 of 28 pairs swap: docling/pymupdf4llm, docstruct/langchain, langchain/llamaindex, llamaindex_semantic/pymupdf4llm, pymupdf4llm/unstructured
- region_raw against region_both: Kendall tau 0.71 [0.57, 0.86], 4 of 28 pairs swap: docling/pymupdf4llm, llamaindex/pymupdf4llm, llamaindex_semantic/pymupdf4llm, pymupdf4llm/unstructured
- page against span_both: Kendall tau 0.21 [-0.07, 0.36], 11 of 28 pairs swap: docling/docstruct, docling/llamaindex, docling/llamaindex_semantic, docling/pymupdf4llm, docstruct/llamaindex, docstruct/unstructured, langchain/lumberchunker, langchain/unstructured, llamaindex/unstructured, lumberchunker/unstructured, pymupdf4llm/unstructured
- page against region_both: Kendall tau 0.07 [-0.14, 0.29], 13 of 28 pairs swap: docling/docstruct, docling/llamaindex, docling/llamaindex_semantic, docling/pymupdf4llm, docstruct/langchain, docstruct/llamaindex, docstruct/unstructured, langchain/lumberchunker, langchain/unstructured, llamaindex/pymupdf4llm, llamaindex/unstructured, lumberchunker/unstructured, pymupdf4llm/unstructured
- span_both against region_both: Kendall tau 0.86 [0.71, 1.00], 2 of 28 pairs swap: docstruct/langchain, llamaindex/pymupdf4llm
- DocStruct minus each, span_both: docling +0.380 [+0.338, +0.420]; langchain -0.027 [-0.063, +0.010]; llamaindex +0.017 [-0.018, +0.056]; llamaindex_semantic +0.135 [+0.075, +0.188]; lumberchunker -0.054 [-0.083, -0.028]; pymupdf4llm +0.051 [+0.006, +0.091]; unstructured +0.090 [+0.055, +0.125]
- DocStruct minus each, region_both: docling +0.428 [+0.372, +0.481]; langchain +0.026 [-0.028, +0.086]; llamaindex +0.072 [+0.020, +0.136]; llamaindex_semantic +0.185 [+0.125, +0.242]; lumberchunker -0.063 [-0.094, -0.033]; pymupdf4llm +0.070 [+0.020, +0.116]; unstructured +0.116 [+0.078, +0.158]
- raw: any two rules disagree 64.2%, only the page rule says found 41.0%
- both: any two rules disagree 30.9%, only the page rule says found 18.4%

## text, 500 words: 2666 questions, 95 documents

| chunker | page | span_raw | span_both | region_raw | region_both |
|---|---|---|---|---|---|
| docling | 0.935 (2) | 0.910 (1) | 0.911 (2) | 0.879 (1) | 0.884 (1) |
| docstruct | 0.682 (6) | 0.760 (6) | 0.764 (6) | 0.672 (5) | 0.677 (5) |
| langchain | 0.913 (3) | 0.866 (4) | 0.871 (4) | 0.789 (4) | 0.797 (4) |
| llamaindex | 0.771 (5) | 0.783 (5) | 0.794 (5) | 0.658 (6) | 0.664 (6) |
| llamaindex_semantic | 0.391 (8) | 0.452 (8) | 0.459 (8) | 0.356 (8) | 0.359 (8) |
| lumberchunker | 0.862 (4) | 0.889 (3) | 0.892 (3) | 0.838 (3) | 0.843 (3) |
| pymupdf4llm | 0.587 (7) | 0.737 (7) | 0.752 (7) | 0.628 (7) | 0.652 (7) |
| unstructured | 0.943 (1) | 0.908 (2) | 0.913 (1) | 0.838 (2) | 0.845 (2) |

- span_raw against span_both: Kendall tau 0.93 [0.86, 1.00], 1 of 28 pairs swap: docling/unstructured
- region_raw against region_both: Kendall tau 1.00 [0.86, 1.00], 0 of 28 pairs swap: none
- page against span_both: Kendall tau 0.93 [0.79, 1.00], 1 of 28 pairs swap: langchain/lumberchunker
- page against region_both: Kendall tau 0.79 [0.64, 0.93], 3 of 28 pairs swap: docling/unstructured, docstruct/llamaindex, langchain/lumberchunker
- span_both against region_both: Kendall tau 0.86 [0.71, 1.00], 2 of 28 pairs swap: docling/unstructured, docstruct/llamaindex
- DocStruct minus each, span_both: docling -0.147 [-0.175, -0.121]; langchain -0.108 [-0.139, -0.076]; llamaindex -0.030 [-0.062, +0.002]; llamaindex_semantic +0.305 [+0.269, +0.342]; lumberchunker -0.128 [-0.148, -0.109]; pymupdf4llm +0.012 [-0.013, +0.036]; unstructured -0.149 [-0.174, -0.125]
- DocStruct minus each, region_both: docling -0.208 [-0.240, -0.174]; langchain -0.120 [-0.174, -0.065]; llamaindex +0.012 [-0.033, +0.059]; llamaindex_semantic +0.318 [+0.277, +0.359]; lumberchunker -0.166 [-0.191, -0.143]; pymupdf4llm +0.025 [-0.003, +0.055]; unstructured -0.168 [-0.200, -0.134]
- raw: any two rules disagree 16.8%, only the page rule says found 4.5%
- both: any two rules disagree 16.4%, only the page rule says found 4.1%

## text, 1,000 words: 2666 questions, 95 documents

| chunker | page | span_raw | span_both | region_raw | region_both |
|---|---|---|---|---|---|
| docling | 0.963 (2) | 0.940 (2) | 0.942 (2) | 0.914 (1) | 0.920 (1) |
| docstruct | 0.827 (6) | 0.898 (5) | 0.902 (6) | 0.813 (5) | 0.820 (5) |
| langchain | 0.961 (3) | 0.904 (4) | 0.909 (4) | 0.825 (4) | 0.835 (4) |
| llamaindex | 0.889 (5) | 0.862 (7) | 0.869 (7) | 0.757 (7) | 0.763 (7) |
| llamaindex_semantic | 0.539 (8) | 0.628 (8) | 0.639 (8) | 0.502 (8) | 0.508 (8) |
| lumberchunker | 0.932 (4) | 0.938 (3) | 0.942 (3) | 0.901 (2) | 0.907 (2) |
| pymupdf4llm | 0.745 (7) | 0.886 (6) | 0.903 (5) | 0.776 (6) | 0.801 (6) |
| unstructured | 0.975 (1) | 0.947 (1) | 0.953 (1) | 0.882 (3) | 0.890 (3) |

- span_raw against span_both: Kendall tau 0.93 [0.79, 1.00], 1 of 28 pairs swap: docstruct/pymupdf4llm
- region_raw against region_both: Kendall tau 1.00 [0.93, 1.00], 0 of 28 pairs swap: none
- page against span_both: Kendall tau 0.71 [0.50, 0.79], 4 of 28 pairs swap: docstruct/llamaindex, docstruct/pymupdf4llm, langchain/lumberchunker, llamaindex/pymupdf4llm
- page against region_both: Kendall tau 0.64 [0.43, 0.71], 5 of 28 pairs swap: docling/unstructured, docstruct/llamaindex, langchain/lumberchunker, llamaindex/pymupdf4llm, lumberchunker/unstructured
- span_both against region_both: Kendall tau 0.79 [0.57, 0.86], 3 of 28 pairs swap: docling/unstructured, docstruct/pymupdf4llm, lumberchunker/unstructured
- DocStruct minus each, span_both: docling -0.040 [-0.058, -0.022]; langchain -0.007 [-0.032, +0.018]; llamaindex +0.033 [+0.010, +0.057]; llamaindex_semantic +0.263 [+0.226, +0.305]; lumberchunker -0.040 [-0.052, -0.028]; pymupdf4llm -0.001 [-0.014, +0.012]; unstructured -0.051 [-0.068, -0.035]
- DocStruct minus each, region_both: docling -0.100 [-0.125, -0.074]; langchain -0.015 [-0.066, +0.041]; llamaindex +0.057 [+0.012, +0.106]; llamaindex_semantic +0.312 [+0.269, +0.358]; lumberchunker -0.087 [-0.105, -0.070]; pymupdf4llm +0.019 [+0.001, +0.041]; unstructured -0.070 [-0.097, -0.042]
- raw: any two rules disagree 14.3%, only the page rule says found 4.0%
- both: any two rules disagree 13.8%, only the page rule says found 3.5%

## text, 2,000 words: 2666 questions, 95 documents

| chunker | page | span_raw | span_both | region_raw | region_both |
|---|---|---|---|---|---|
| docling | 0.982 (3) | 0.959 (3) | 0.961 (3) | 0.939 (2) | 0.946 (2) |
| docstruct | 0.912 (6) | 0.950 (4) | 0.954 (4) | 0.897 (4) | 0.903 (4) |
| langchain | 0.984 (2) | 0.931 (6) | 0.937 (6) | 0.853 (6) | 0.862 (6) |
| llamaindex | 0.953 (5) | 0.908 (7) | 0.914 (7) | 0.812 (7) | 0.818 (7) |
| llamaindex_semantic | 0.696 (8) | 0.792 (8) | 0.804 (8) | 0.654 (8) | 0.660 (8) |
| lumberchunker | 0.971 (4) | 0.969 (1) | 0.972 (2) | 0.944 (1) | 0.950 (1) |
| pymupdf4llm | 0.855 (7) | 0.934 (5) | 0.950 (5) | 0.861 (5) | 0.886 (5) |
| unstructured | 0.991 (1) | 0.967 (2) | 0.973 (1) | 0.910 (3) | 0.918 (3) |

- span_raw against span_both: Kendall tau 0.93 [0.79, 1.00], 1 of 28 pairs swap: lumberchunker/unstructured
- region_raw against region_both: Kendall tau 1.00 [0.86, 1.00], 0 of 28 pairs swap: none
- page against span_both: Kendall tau 0.50 [0.29, 0.64], 7 of 28 pairs swap: docling/langchain, docling/lumberchunker, docstruct/langchain, docstruct/llamaindex, langchain/lumberchunker, langchain/pymupdf4llm, llamaindex/pymupdf4llm
- page against region_both: Kendall tau 0.36 [0.29, 0.57], 9 of 28 pairs swap: docling/langchain, docling/lumberchunker, docling/unstructured, docstruct/langchain, docstruct/llamaindex, langchain/lumberchunker, langchain/pymupdf4llm, llamaindex/pymupdf4llm, lumberchunker/unstructured
- span_both against region_both: Kendall tau 0.86 [0.64, 0.93], 2 of 28 pairs swap: docling/unstructured, lumberchunker/unstructured
- DocStruct minus each, span_both: docling -0.007 [-0.020, +0.007]; langchain +0.017 [-0.005, +0.042]; llamaindex +0.041 [+0.022, +0.062]; llamaindex_semantic +0.151 [+0.114, +0.192]; lumberchunker -0.018 [-0.027, -0.009]; pymupdf4llm +0.004 [-0.004, +0.013]; unstructured -0.018 [-0.028, -0.009]
- DocStruct minus each, region_both: docling -0.043 [-0.063, -0.022]; langchain +0.041 [-0.013, +0.101]; llamaindex +0.084 [+0.037, +0.138]; llamaindex_semantic +0.242 [+0.195, +0.296]; lumberchunker -0.047 [-0.062, -0.033]; pymupdf4llm +0.017 [+0.003, +0.032]; unstructured -0.015 [-0.037, +0.010]
- raw: any two rules disagree 11.8%, only the page rule says found 3.5%
- both: any two rules disagree 11.1%, only the page rule says found 2.9%
