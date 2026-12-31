# Rankings with and without evidence markup

7 chunkers, 189 questions they all answered, 84 documents, 0 failed tool-document pairs.

## all: 189 questions, 84 documents

MRR (place). `both` strips markup from the evidence and the chunks.

| chunker | page | span raw | span gold | span both | span words | region raw | region gold | region both | region words |
|---|---|---|---|---|---|---|---|---|---|
| docling | 0.180 (7) | 0.108 (7) | 0.107 (6) | 0.107 (7) | 0.123 (7) | 0.109 (7) | 0.107 (7) | 0.109 (7) | 0.183 (6) |
| docstruct | 0.260 (2) | 0.206 (2) | 0.206 (2) | 0.207 (3) | 0.261 (3) | 0.183 (3) | 0.180 (3) | 0.180 (4) | 0.187 (5) |
| langchain | 0.221 (4) | 0.195 (5) | 0.187 (5) | 0.192 (5) | 0.199 (5) | 0.184 (2) | 0.184 (2) | 0.184 (3) | 0.188 (4) |
| llamaindex | 0.258 (3) | 0.196 (4) | 0.193 (4) | 0.193 (4) | 0.236 (4) | 0.171 (4) | 0.169 (4) | 0.174 (5) | 0.182 (7) |
| llamaindex_semantic | 0.301 (1) | 0.430 (1) | 0.404 (1) | 0.407 (1) | 0.504 (1) | 0.325 (1) | 0.320 (1) | 0.320 (1) | 0.338 (1) |
| pymupdf4llm | 0.181 (6) | 0.199 (3) | 0.199 (3) | 0.279 (2) | 0.332 (2) | 0.156 (6) | 0.156 (6) | 0.219 (2) | 0.235 (2) |
| unstructured | 0.196 (5) | 0.111 (6) | 0.101 (7) | 0.109 (6) | 0.127 (6) | 0.166 (5) | 0.166 (5) | 0.166 (6) | 0.189 (3) |

- **span**: raw against both, Kendall tau 0.90 [0.62, 1.00]; 1 of 21 pairs swap: docstruct/pymupdf4llm (64% then 99%)
- **span**: raw against words, Kendall tau 0.90 [0.43, 1.00]; 1 of 21 pairs swap: docstruct/pymupdf4llm (64% then 99%)
- **region**: raw against both, Kendall tau 0.62 [0.43, 1.00]; 4 of 21 pairs swap: docstruct/pymupdf4llm (85% then 89%), langchain/pymupdf4llm (86% then 89%), llamaindex/pymupdf4llm (74% then 94%), pymupdf4llm/unstructured (67% then 97%)
- **region**: raw against words, Kendall tau 0.24 [0.05, 0.81]; 8 of 21 pairs swap: docling/llamaindex (98% then 50%), docstruct/pymupdf4llm (85% then 94%), docstruct/unstructured (74% then 54%), langchain/pymupdf4llm (86% then 95%), langchain/unstructured (74% then 52%), llamaindex/pymupdf4llm (74% then 96%), llamaindex/unstructured (56% then 60%), pymupdf4llm/unstructured (67% then 95%)
- tau with the page rule: span_raw 0.71, span_gold 0.62, span_both 0.62, span_words 0.62, region_raw 0.81, region_gold 0.81, region_both 0.43, region_words 0.05

Found in the top 5, mean over chunkers, and how often one rule disagrees:

| variant | page | span | region | any two rules disagree | only page says found | wrong page: span | wrong page: region |
|---|---|---|---|---|---|---|---|
| raw | 36.4% | 31.5% | 28.9% | 19.0% | 8.9% | 0.9% | 0.3% |
| gold | 36.4% | 30.5% | 28.6% | 18.9% | 9.1% | 0.9% | 0.3% |
| both | 36.4% | 33.1% | 30.6% | 17.3% | 7.3% | 1.0% | 0.3% |
| words | 36.4% | 37.9% | 34.5% | 21.4% | 5.3% | 5.2% | 1.8% |

Only the page rule says found, per chunker:

| chunker | raw | gold | both | words |
|---|---|---|---|---|
| docling | 11.6% | 12.2% | 12.2% | 3.7% |
| docstruct | 11.6% | 11.6% | 11.6% | 10.1% |
| langchain | 3.2% | 3.2% | 3.2% | 3.2% |
| llamaindex | 12.7% | 13.2% | 12.7% | 11.1% |
| llamaindex_semantic | 2.1% | 2.1% | 2.1% | 2.1% |
| pymupdf4llm | 12.2% | 12.2% | 0.0% | 0.0% |
| unstructured | 9.0% | 9.0% | 9.0% | 6.9% |

## table: 134 questions, 74 documents

MRR (place). `both` strips markup from the evidence and the chunks.

| chunker | page | span raw | span gold | span both | span words | region raw | region gold | region both | region words |
|---|---|---|---|---|---|---|---|---|---|
| docling | 0.100 (6) | 0.010 (7) | 0.007 (7) | 0.007 (7) | 0.018 (7) | 0.015 (6) | 0.015 (6) | 0.015 (7) | 0.112 (5) |
| docstruct | 0.205 (1) | 0.115 (2) | 0.117 (2) | 0.117 (3) | 0.160 (3) | 0.122 (2) | 0.118 (2) | 0.118 (2) | 0.126 (3) |
| langchain | 0.132 (4) | 0.113 (3) | 0.109 (3) | 0.109 (4) | 0.111 (5) | 0.110 (3) | 0.110 (3) | 0.110 (3) | 0.110 (6) |
| llamaindex | 0.182 (3) | 0.106 (4) | 0.102 (4) | 0.102 (5) | 0.133 (4) | 0.088 (5) | 0.084 (5) | 0.092 (6) | 0.097 (7) |
| llamaindex_semantic | 0.204 (2) | 0.313 (1) | 0.276 (1) | 0.281 (1) | 0.382 (1) | 0.202 (1) | 0.195 (1) | 0.195 (1) | 0.215 (1) |
| pymupdf4llm | 0.091 (7) | 0.028 (6) | 0.028 (6) | 0.134 (2) | 0.183 (2) | 0.013 (7) | 0.013 (7) | 0.095 (5) | 0.116 (4) |
| unstructured | 0.123 (5) | 0.032 (5) | 0.031 (5) | 0.033 (6) | 0.035 (6) | 0.098 (4) | 0.097 (4) | 0.097 (4) | 0.127 (2) |

- **span**: raw against both, Kendall tau 0.62 [0.52, 0.90]; 4 of 21 pairs swap: docstruct/pymupdf4llm (100% then 73%), langchain/pymupdf4llm (100% then 82%), llamaindex/pymupdf4llm (100% then 87%), pymupdf4llm/unstructured (61% then 100%)
- **span**: raw against words, Kendall tau 0.52 [0.33, 0.81]; 5 of 21 pairs swap: docstruct/pymupdf4llm (100% then 76%), langchain/llamaindex (64% then 83%), langchain/pymupdf4llm (100% then 98%), llamaindex/pymupdf4llm (100% then 93%), pymupdf4llm/unstructured (61% then 100%)
- **region**: raw against both, Kendall tau 0.81 [0.52, 1.00]; 2 of 21 pairs swap: docling/pymupdf4llm (54% then 100%), llamaindex/pymupdf4llm (100% then 54%)
- **region**: raw against words, Kendall tau 0.33 [0.05, 0.90]; 7 of 21 pairs swap: docling/langchain (100% then 53%), docling/llamaindex (100% then 70%), docling/pymupdf4llm (54% then 53%), docstruct/unstructured (84% then 51%), langchain/pymupdf4llm (100% then 57%), langchain/unstructured (67% then 71%), llamaindex/pymupdf4llm (100% then 76%)
- tau with the page rule: span_raw 0.71, span_gold 0.71, span_both 0.33, span_words 0.43, region_raw 0.71, region_gold 0.71, region_both 0.52, region_words 0.05

Found in the top 5, mean over chunkers, and how often one rule disagrees:

| variant | page | span | region | any two rules disagree | only page says found | wrong page: span | wrong page: region |
|---|---|---|---|---|---|---|---|
| raw | 28.5% | 18.4% | 18.3% | 18.0% | 10.6% | 0.2% | 0.3% |
| gold | 28.5% | 17.6% | 18.0% | 17.4% | 10.8% | 0.2% | 0.3% |
| both | 28.5% | 20.9% | 20.7% | 15.5% | 8.2% | 0.3% | 0.3% |
| words | 28.5% | 25.6% | 24.9% | 20.4% | 5.8% | 2.4% | 1.2% |

Only the page rule says found, per chunker:

| chunker | raw | gold | both | words |
|---|---|---|---|---|
| docling | 14.9% | 15.7% | 15.7% | 3.7% |
| docstruct | 12.7% | 12.7% | 12.7% | 11.2% |
| langchain | 3.0% | 3.0% | 3.0% | 3.0% |
| llamaindex | 15.7% | 16.4% | 15.7% | 14.2% |
| llamaindex_semantic | 2.2% | 2.2% | 2.2% | 2.2% |
| pymupdf4llm | 17.2% | 17.2% | 0.0% | 0.0% |
| unstructured | 8.2% | 8.2% | 8.2% | 6.0% |

## text: 55 questions, 28 documents

MRR (place). `both` strips markup from the evidence and the chunks.

| chunker | page | span raw | span gold | span both | span words | region raw | region gold | region both | region words |
|---|---|---|---|---|---|---|---|---|---|
| docling | 0.375 (6) | 0.348 (6) | 0.348 (6) | 0.348 (6) | 0.378 (6) | 0.339 (5) | 0.330 (7) | 0.339 (5) | 0.355 (5) |
| docstruct | 0.394 (5) | 0.428 (3) | 0.422 (3) | 0.428 (3) | 0.509 (3) | 0.332 (7) | 0.332 (6) | 0.332 (7) | 0.334 (7) |
| langchain | 0.438 (3) | 0.395 (5) | 0.377 (5) | 0.395 (5) | 0.412 (5) | 0.364 (4) | 0.364 (4) | 0.364 (4) | 0.377 (4) |
| llamaindex | 0.445 (2) | 0.414 (4) | 0.414 (4) | 0.414 (4) | 0.488 (4) | 0.375 (3) | 0.375 (3) | 0.375 (3) | 0.392 (3) |
| llamaindex_semantic | 0.538 (1) | 0.716 (1) | 0.716 (1) | 0.716 (1) | 0.802 (1) | 0.624 (1) | 0.624 (1) | 0.624 (1) | 0.637 (1) |
| pymupdf4llm | 0.398 (4) | 0.618 (2) | 0.618 (2) | 0.630 (2) | 0.694 (2) | 0.505 (2) | 0.505 (2) | 0.523 (2) | 0.527 (2) |
| unstructured | 0.373 (7) | 0.304 (7) | 0.273 (7) | 0.292 (7) | 0.350 (7) | 0.334 (6) | 0.334 (5) | 0.334 (6) | 0.339 (6) |

- **span**: raw against both, Kendall tau 1.00 [0.90, 1.00]; 0 of 21 pairs swap: none
- **span**: raw against words, Kendall tau 1.00 [0.62, 1.00]; 0 of 21 pairs swap: none
- **region**: raw against both, Kendall tau 1.00 [0.90, 1.00]; 0 of 21 pairs swap: none
- **region**: raw against words, Kendall tau 1.00 [0.81, 1.00]; 0 of 21 pairs swap: none
- tau with the page rule: span_raw 0.62, span_gold 0.62, span_both 0.62, span_words 0.62, region_raw 0.62, region_gold 0.62, region_both 0.62, region_words 0.62

Found in the top 5, mean over chunkers, and how often one rule disagrees:

| variant | page | span | region | any two rules disagree | only page says found | wrong page: span | wrong page: region |
|---|---|---|---|---|---|---|---|
| raw | 55.6% | 63.4% | 54.5% | 21.3% | 4.9% | 2.6% | 0.3% |
| gold | 55.6% | 62.1% | 54.5% | 22.6% | 4.9% | 2.7% | 0.3% |
| both | 55.6% | 62.9% | 54.8% | 21.8% | 4.9% | 2.8% | 0.3% |
| words | 55.6% | 68.1% | 57.9% | 23.9% | 4.2% | 12.4% | 3.4% |

Only the page rule says found, per chunker:

| chunker | raw | gold | both | words |
|---|---|---|---|---|
| docling | 3.6% | 3.6% | 3.6% | 3.6% |
| docstruct | 9.1% | 9.1% | 9.1% | 7.3% |
| langchain | 3.6% | 3.6% | 3.6% | 3.6% |
| llamaindex | 5.5% | 5.5% | 5.5% | 3.6% |
| llamaindex_semantic | 1.8% | 1.8% | 1.8% | 1.8% |
| pymupdf4llm | 0.0% | 0.0% | 0.0% | 0.0% |
| unstructured | 10.9% | 10.9% | 10.9% | 9.1% |

## Chunk sizes

| chunker | chunks | words per chunk |
|---|---|---|
| docling | 68384 | 121 |
| docstruct | 19895 | 318 |
| langchain | 50631 | 131 |
| llamaindex | 20127 | 323 |
| llamaindex_semantic | 9977 | 616 |
| pymupdf4llm | 11885 | 492 |
| unstructured | 69411 | 88 |
