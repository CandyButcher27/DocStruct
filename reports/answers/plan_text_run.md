# Simulated text-only answer run

`scripts/plan_text_run.py`, Actions run 52540815031. No model was called.

```
1000 words. chunker: page span region expected-correct
  docling: 0.965 0.942 0.921 0.887
  docstruct: 0.858 0.901 0.817 0.806
  langchain: 0.963 0.909 0.835 0.850
  llamaindex: 0.901 0.869 0.762 0.797
  llamaindex_semantic: 0.719 0.738 0.542 0.637
  lumberchunker: 0.940 0.941 0.907 0.875
  pymupdf4llm: 0.795 0.899 0.795 0.778
  unstructured: 0.976 0.953 0.891 0.884
  tau with expected answers: page 0.79 span 0.86 region 0.86
  500 questions x 8: span-page -0.05 [-0.29, +0.21], above 0 in 27%; region-page -0.00 [-0.29, +0.29], above 0 in 41%; cost $0.79
  1000 questions x 8: span-page +0.03 [-0.29, +0.29], above 0 in 50%; region-page +0.07 [-0.21, +0.36], above 0 in 61%; cost $1.58
  2666 questions x 8: span-page -0.01 [-0.21, +0.21], above 0 in 36%; region-page +0.03 [-0.21, +0.29], above 0 in 48%; cost $4.20
2000 words. chunker: page span region expected-correct
  docling: 0.982 0.961 0.946 0.906
  docstruct: 0.926 0.953 0.900 0.868
  langchain: 0.985 0.937 0.862 0.871
  llamaindex: 0.957 0.915 0.818 0.843
  llamaindex_semantic: 0.802 0.851 0.675 0.722
  lumberchunker: 0.974 0.972 0.948 0.907
  pymupdf4llm: 0.874 0.950 0.883 0.843
  unstructured: 0.992 0.972 0.917 0.901
  tau with expected answers: page 0.50 span 0.71 region 0.86
  500 questions x 8: span-page -0.02 [-0.43, +0.36], above 0 in 43%; region-page +0.10 [-0.29, +0.46], above 0 in 67%; cost $1.55
  1000 questions x 8: span-page +0.08 [-0.32, +0.43], above 0 in 64%; region-page +0.19 [-0.18, +0.54], above 0 in 79%; cost $3.11
  2666 questions x 8: span-page +0.14 [-0.14, +0.43], above 0 in 74%; region-page +0.22 [-0.07, +0.50], above 0 in 89%; cost $8.28

```
