# Table questions scored with repaired evidence

First 2,000 words retrieved, markup removed. Share of table questions found.

| chunker | page | span | region | span repaired | region repaired |
|---|---|---|---|---|---|
| lumberchunker | 0.933 | 0.835 | 0.783 | 0.860 | 0.776 |
| docstruct | 0.887 | 0.780 | 0.721 | 0.815 | 0.744 |
| pymupdf4llm | 0.674 | 0.732 | 0.652 | 0.791 | 0.686 |
| langchain | 0.940 | 0.806 | 0.693 | 0.743 | 0.610 |
| llamaindex_semantic | 0.706 | 0.652 | 0.532 | 0.733 | 0.528 |
| llamaindex | 0.900 | 0.767 | 0.652 | 0.711 | 0.558 |
| unstructured | 0.955 | 0.693 | 0.606 | 0.641 | 0.535 |
| docling | 0.929 | 0.401 | 0.295 | 0.485 | 0.365 |

The three rules disagree on 31.8% of cases with the evidence as marked.

The three rules disagree on 36.2% of cases with the evidence repaired.

Agreement with a correct answer, 250 saved answers.

| rule | agree [95%] |
|---|---|
| page | 76.1% [70.0%, 82.8%] |
| span | 78.1% [72.0%, 84.5%] |
| region | 76.1% [69.5%, 82.3%] |
| span repaired | 74.0% [67.6%, 81.0%] |
| region repaired | 74.7% [67.6%, 81.7%] |
| span repaired minus span | -4.1% [-9.3%, 1.4%] |
| region repaired minus region | -1.4% [-8.2%, 5.4%] |
| span repaired minus page | -2.1% [-9.0%, 4.9%] |
| region repaired minus page | -1.4% [-8.7%, 5.5%] |

