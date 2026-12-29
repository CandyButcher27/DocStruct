# Rankings with and without evidence markup

8 chunkers, 3558 questions they all answered, 95 documents, 0 failed tool-document pairs.


## all: 3558 questions, 95 documents

MRR (place). `both` strips markup from the evidence and the chunks.

| chunker | page | span raw | span gold | span both | span words | region raw | region gold | region both | region words |
|---|---|---|---|---|---|---|---|---|---|
| docling | 0.799 (1) | 0.663 (4) | 0.689 (8) | 0.691 (8) | 0.765 (6) | 0.627 (3) | 0.642 (3) | 0.643 (4) | 0.717 (4) |
| docstruct | 0.757 (4) | 0.714 (1) | 0.787 (2) | 0.791 (2) | 0.835 (2) | 0.678 (2) | 0.712 (2) | 0.716 (3) | 0.766 (3) |
| langchain | 0.756 (5) | 0.641 (8) | 0.713 (6) | 0.714 (6) | 0.748 (8) | 0.603 (6) | 0.633 (4) | 0.637 (5) | 0.677 (7) |
| llamaindex | 0.729 (6) | 0.648 (7) | 0.722 (4) | 0.723 (5) | 0.767 (5) | 0.589 (7) | 0.620 (7) | 0.623 (7) | 0.670 (8) |
| llamaindex_semantic | 0.652 (8) | 0.654 (6) | 0.730 (3) | 0.733 (4) | 0.788 (4) | 0.575 (8) | 0.611 (8) | 0.616 (8) | 0.688 (5) |
| lumberchunker | 0.785 (3) | 0.710 (2) | 0.788 (1) | 0.790 (3) | 0.824 (3) | 0.699 (1) | 0.735 (1) | 0.739 (1) | 0.774 (1) |
| pymupdf4llm | 0.671 (7) | 0.699 (3) | 0.722 (5) | 0.814 (1) | 0.852 (1) | 0.604 (4) | 0.622 (6) | 0.721 (2) | 0.772 (2) |
| unstructured | 0.796 (2) | 0.657 (5) | 0.704 (7) | 0.708 (7) | 0.752 (7) | 0.603 (5) | 0.630 (5) | 0.633 (6) | 0.681 (6) |

- **span**: raw against both, Kendall tau 0.36 [0.21, 0.79]; 9 of 28 pairs swap: docling/langchain (87% then 87%), docling/llamaindex (77% then 95%), docling/llamaindex_semantic (68% then 99%), docling/unstructured (86% then 98%), docstruct/pymupdf4llm (98% then 100%), langchain/unstructured (78% then 62%), llamaindex/unstructured (66% then 78%), llamaindex_semantic/unstructured (56% then 95%), lumberchunker/pymupdf4llm (89% then 100%)
- **span**: raw against words, Kendall tau 0.57 [0.36, 0.86]; 6 of 28 pairs swap: docling/llamaindex (77% then 56%), docling/llamaindex_semantic (68% then 95%), docstruct/pymupdf4llm (98% then 97%), llamaindex/unstructured (66% then 76%), llamaindex_semantic/unstructured (56% then 98%), lumberchunker/pymupdf4llm (89% then 100%)
- **region**: raw against both, Kendall tau 0.79 [0.36, 0.93]; 3 of 28 pairs swap: docling/pymupdf4llm (99% then 100%), docstruct/pymupdf4llm (100% then 71%), langchain/unstructured (50% then 58%)
- **region**: raw against words, Kendall tau 0.64 [0.21, 0.79]; 5 of 28 pairs swap: docling/pymupdf4llm (99% then 100%), docstruct/pymupdf4llm (100% then 72%), langchain/llamaindex_semantic (98% then 74%), llamaindex/llamaindex_semantic (86% then 88%), llamaindex_semantic/unstructured (91% then 67%)
- tau with the page rule: span_raw 0.14, span_gold -0.29, span_both -0.50, span_words -0.29, region_raw 0.50, region_gold 0.57, region_both 0.29, region_words 0.14

Found in the top 5, mean over chunkers, and how often one rule disagrees:

| variant | page | span | region | any two rules disagree | only page says found | wrong page: span | wrong page: region |
|---|---|---|---|---|---|---|---|
| raw | 89.2% | 76.2% | 73.6% | 24.1% | 13.3% | 5.1% | 1.1% |
| gold | 89.2% | 83.6% | 77.2% | 18.1% | 9.3% | 5.2% | 1.2% |
| both | 89.2% | 85.2% | 79.2% | 16.5% | 7.9% | 5.4% | 1.2% |
| words | 89.2% | 88.6% | 84.2% | 13.5% | 5.6% | 10.5% | 2.7% |

Only the page rule says found, per chunker:

| chunker | raw | gold | both | words |
|---|---|---|---|---|
| docling | 18.6% | 15.9% | 15.8% | 8.0% |
| docstruct | 9.8% | 5.8% | 5.4% | 3.5% |
| langchain | 14.2% | 9.3% | 9.2% | 8.4% |
| llamaindex | 14.1% | 9.1% | 9.0% | 7.7% |
| llamaindex_semantic | 10.8% | 5.6% | 5.6% | 3.9% |
| lumberchunker | 9.6% | 5.4% | 5.1% | 3.6% |
| pymupdf4llm | 13.5% | 11.3% | 1.1% | 0.9% |
| unstructured | 16.0% | 12.2% | 11.7% | 9.1% |

## table: 847 questions, 48 documents

MRR (place). `both` strips markup from the evidence and the chunks.

| chunker | page | span raw | span gold | span both | span words | region raw | region gold | region both | region words |
|---|---|---|---|---|---|---|---|---|---|
| docling | 0.660 (3) | 0.183 (8) | 0.288 (7) | 0.291 (8) | 0.494 (7) | 0.168 (7) | 0.217 (7) | 0.218 (8) | 0.443 (7) |
| docstruct | 0.681 (2) | 0.299 (3) | 0.594 (2) | 0.600 (4) | 0.647 (3) | 0.416 (2) | 0.532 (2) | 0.542 (2) | 0.607 (3) |
| langchain | 0.617 (6) | 0.240 (5) | 0.522 (5) | 0.526 (6) | 0.565 (6) | 0.326 (5) | 0.434 (5) | 0.446 (6) | 0.506 (6) |
| llamaindex | 0.631 (5) | 0.275 (4) | 0.547 (4) | 0.554 (5) | 0.592 (5) | 0.350 (4) | 0.464 (4) | 0.472 (5) | 0.529 (5) |
| llamaindex_semantic | 0.583 (7) | 0.307 (2) | 0.590 (3) | 0.600 (3) | 0.675 (1) | 0.361 (3) | 0.498 (3) | 0.510 (4) | 0.608 (2) |
| lumberchunker | 0.695 (1) | 0.311 (1) | 0.628 (1) | 0.633 (1) | 0.660 (2) | 0.439 (1) | 0.572 (1) | 0.581 (1) | 0.627 (1) |
| pymupdf4llm | 0.509 (8) | 0.188 (7) | 0.263 (8) | 0.602 (2) | 0.638 (4) | 0.123 (8) | 0.165 (8) | 0.518 (3) | 0.581 (4) |
| unstructured | 0.654 (4) | 0.225 (6) | 0.419 (6) | 0.429 (7) | 0.480 (8) | 0.255 (6) | 0.356 (6) | 0.361 (7) | 0.413 (8) |

- **span**: raw against both, Kendall tau 0.64 [0.36, 0.79]; 5 of 28 pairs swap: docstruct/pymupdf4llm (100% then 55%), langchain/pymupdf4llm (99% then 99%), llamaindex/pymupdf4llm (100% then 92%), llamaindex_semantic/pymupdf4llm (100% then 54%), pymupdf4llm/unstructured (100% then 100%)
- **span**: raw against words, Kendall tau 0.64 [0.29, 0.79]; 5 of 28 pairs swap: docling/unstructured (100% then 72%), langchain/pymupdf4llm (99% then 97%), llamaindex/pymupdf4llm (100% then 88%), llamaindex_semantic/lumberchunker (57% then 66%), pymupdf4llm/unstructured (100% then 100%)
- **region**: raw against both, Kendall tau 0.64 [0.50, 0.79]; 5 of 28 pairs swap: docling/pymupdf4llm (100% then 100%), langchain/pymupdf4llm (100% then 98%), llamaindex/pymupdf4llm (100% then 88%), llamaindex_semantic/pymupdf4llm (100% then 61%), pymupdf4llm/unstructured (100% then 100%)
- **region**: raw against words, Kendall tau 0.57 [0.29, 0.64]; 6 of 28 pairs swap: docling/pymupdf4llm (100% then 100%), docling/unstructured (100% then 93%), docstruct/llamaindex_semantic (97% then 51%), langchain/pymupdf4llm (100% then 99%), llamaindex/pymupdf4llm (100% then 92%), pymupdf4llm/unstructured (100% then 100%)
- tau with the page rule: span_raw 0.21, span_gold 0.36, span_both -0.14, span_words 0.00, region_raw 0.36, region_gold 0.36, region_both 0.00, region_words 0.07

Found in the top 5, mean over chunkers, and how often one rule disagrees:

| variant | page | span | region | any two rules disagree | only page says found | wrong page: span | wrong page: region |
|---|---|---|---|---|---|---|---|
| raw | 80.8% | 31.0% | 38.7% | 60.2% | 39.4% | 1.0% | 0.2% |
| gold | 80.8% | 59.6% | 51.4% | 36.8% | 24.8% | 1.3% | 0.4% |
| both | 80.8% | 66.0% | 58.2% | 31.0% | 19.2% | 1.5% | 0.5% |
| words | 80.8% | 73.1% | 68.1% | 23.6% | 13.6% | 3.1% | 1.2% |

Only the page rule says found, per chunker:

| chunker | raw | gold | both | words |
|---|---|---|---|---|
| docling | 60.8% | 50.1% | 49.9% | 23.8% |
| docstruct | 31.6% | 16.2% | 15.2% | 11.9% |
| langchain | 35.3% | 17.1% | 16.4% | 14.3% |
| llamaindex | 33.8% | 16.9% | 15.9% | 13.3% |
| llamaindex_semantic | 28.1% | 11.5% | 10.4% | 5.5% |
| lumberchunker | 29.0% | 12.4% | 11.7% | 9.7% |
| pymupdf4llm | 49.2% | 42.0% | 3.0% | 3.4% |
| unstructured | 47.1% | 32.6% | 31.1% | 26.8% |

## text: 2666 questions, 95 documents

MRR (place). `both` strips markup from the evidence and the chunks.

| chunker | page | span raw | span gold | span both | span words | region raw | region gold | region both | region words |
|---|---|---|---|---|---|---|---|---|---|
| docling | 0.843 (1) | 0.822 (4) | 0.823 (4) | 0.824 (4) | 0.854 (4) | 0.782 (2) | 0.784 (2) | 0.786 (3) | 0.807 (4) |
| docstruct | 0.781 (5) | 0.853 (2) | 0.854 (2) | 0.857 (2) | 0.896 (2) | 0.771 (3) | 0.776 (3) | 0.777 (4) | 0.819 (3) |
| langchain | 0.802 (4) | 0.778 (6) | 0.782 (8) | 0.782 (8) | 0.810 (8) | 0.701 (6) | 0.706 (6) | 0.708 (6) | 0.738 (6) |
| llamaindex | 0.762 (6) | 0.777 (7) | 0.786 (6) | 0.785 (6) | 0.826 (7) | 0.674 (7) | 0.679 (7) | 0.680 (7) | 0.721 (7) |
| llamaindex_semantic | 0.677 (8) | 0.775 (8) | 0.783 (7) | 0.784 (7) | 0.830 (6) | 0.652 (8) | 0.656 (8) | 0.658 (8) | 0.721 (8) |
| lumberchunker | 0.814 (3) | 0.843 (3) | 0.845 (3) | 0.846 (3) | 0.877 (3) | 0.791 (1) | 0.794 (1) | 0.796 (1) | 0.822 (2) |
| pymupdf4llm | 0.723 (7) | 0.868 (1) | 0.871 (1) | 0.884 (1) | 0.920 (1) | 0.765 (4) | 0.771 (4) | 0.788 (2) | 0.833 (1) |
| unstructured | 0.840 (2) | 0.800 (5) | 0.801 (5) | 0.804 (5) | 0.841 (5) | 0.722 (5) | 0.724 (5) | 0.727 (5) | 0.769 (5) |

- **span**: raw against both, Kendall tau 0.86 [0.86, 1.00]; 2 of 28 pairs swap: langchain/llamaindex (54% then 65%), langchain/llamaindex_semantic (57% then 56%)
- **span**: raw against words, Kendall tau 0.79 [0.64, 1.00]; 3 of 28 pairs swap: langchain/llamaindex (54% then 100%), langchain/llamaindex_semantic (57% then 90%), llamaindex/llamaindex_semantic (54% then 62%)
- **region**: raw against both, Kendall tau 0.86 [0.79, 1.00]; 2 of 28 pairs swap: docling/pymupdf4llm (92% then 57%), docstruct/pymupdf4llm (77% then 90%)
- **region**: raw against words, Kendall tau 0.71 [0.50, 0.86]; 4 of 28 pairs swap: docling/docstruct (81% then 85%), docling/pymupdf4llm (92% then 99%), docstruct/pymupdf4llm (77% then 95%), lumberchunker/pymupdf4llm (100% then 89%)
- tau with the page rule: span_raw 0.14, span_gold 0.00, span_both 0.00, span_words -0.07, region_raw 0.50, region_gold 0.50, region_both 0.36, region_words 0.21

Found in the top 5, mean over chunkers, and how often one rule disagrees:

| variant | page | span | region | any two rules disagree | only page says found | wrong page: span | wrong page: region |
|---|---|---|---|---|---|---|---|
| raw | 91.9% | 91.4% | 85.8% | 11.8% | 4.2% | 6.6% | 1.4% |
| gold | 91.9% | 91.9% | 86.3% | 11.4% | 3.8% | 6.6% | 1.5% |
| both | 91.9% | 92.0% | 86.7% | 11.2% | 3.7% | 6.9% | 1.5% |
| words | 91.9% | 93.8% | 89.7% | 10.0% | 3.0% | 13.1% | 3.2% |

Only the page rule says found, per chunker:

| chunker | raw | gold | both | words |
|---|---|---|---|---|
| docling | 4.5% | 4.5% | 4.4% | 2.8% |
| docstruct | 2.0% | 1.9% | 1.8% | 0.7% |
| langchain | 6.5% | 6.0% | 6.0% | 6.3% |
| llamaindex | 6.8% | 5.9% | 6.1% | 5.7% |
| llamaindex_semantic | 4.5% | 3.4% | 3.9% | 3.4% |
| lumberchunker | 2.7% | 2.7% | 2.6% | 1.6% |
| pymupdf4llm | 1.5% | 1.3% | 0.3% | 0.1% |
| unstructured | 5.4% | 5.0% | 4.8% | 3.3% |

## Chunk sizes

| chunker | chunks | words per chunk |
|---|---|---|
| docling | 21034 | 115 |
| docstruct | 6345 | 272 |
| langchain | 13877 | 129 |
| llamaindex | 5794 | 295 |
| llamaindex_semantic | 3366 | 482 |
| lumberchunker | 10019 | 168 |
| pymupdf4llm | 3756 | 425 |
| unstructured | 19036 | 87 |

## Table questions read one by one

100 table questions, `table_audit_labels.csv`. Question: does the text of the five retrieved
chunks contain what is needed to answer? Labelled by Claude (an AI model), not by a human
annotator, with the rule outcome and the chunker hidden. One label each, no second reader.
Drawn before docling's shard 1 of 5 had finished, one chunker per question, at most four
questions per document in each group.

| outcome under `both` | cases (8 chunkers x 847) | read | answer was in the text |
|---|---|---|---|
| all three rules say found | 3,698 | 20 | 20 |
| only the page rule says found | 1,301 | 60 | 21 (35%, 95% interval 24 to 48%) |
| no rule says found | 975 | 20 | 2 |
| other mixtures | 802 | 0 | not checked |

docling holds 11 of the 21, out of 23 read: it writes a table as "row, column = value", so the
evidence string is not there but the answer is.
