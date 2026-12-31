# Which rule matches a correct answer?

Model deepseek-ai/DeepSeek-V4.1-Flash-1214, thinking off, temperature 0. 925 calls, 1,971,396 input and 5,474 output tokens, $0.195. 0 cases failed.

| evidence | outcome | all cases | asked | answered correctly |
|---|---|---|---|---|
| table | all | 3980 | 50 | 86% |
| table | page_only | 1307 | 50 | 42% |
| table | page_and_one | 577 | 50 | 68% |
| table | text_only | 272 | 50 | 40% |
| table | none | 640 | 50 | 2% |
| table | gold | control | 50 | 38% |
| table | nothing | control | 50 | 8% |
| text | all | 18142 | 50 | 94% |
| text | page_only | 779 | 50 | 34% |
| text | page_and_one | 1052 | 50 | 58% |
| text | text_only | 837 | 50 | 32% |
| text | none | 518 | 50 | 18% |
| text | gold | control | 50 | 94% |
| text | nothing | control | 50 | 16% |

Weighted to all cases. `agree`: the rule says found and the answer is correct, or neither. 95% intervals resample documents.

| evidence | rule | agree | correct when found | correct when not found |
|---|---|---|---|---|
| table | page | 76% [70%, 83%] | 74% [67%, 82%] | 13% [7%, 19%] |
| table | span | 78% [72%, 84%] | 81% [75%, 89%] | 30% [19%, 42%] |
| table | region | 76% [69%, 82%] | 84% [78%, 92%] | 37% [27%, 48%] |
| table | span minus page | +2.0% [-4.2%, +6.9%] | | |
| table | region minus page | +0.0% [-7.5%, +5.6%] | | |
| text | page | 89% [81%, 94%] | 90% [82%, 95%] | 27% [17%, 37%] |
| text | span | 89% [82%, 94%] | 90% [82%, 95%] | 27% [16%, 39%] |
| text | region | 89% [82%, 94%] | 93% [85%, 99%] | 38% [29%, 47%] |
| text | span minus page | -0.1% [-1.8%, +1.6%] | | |
| text | region minus page | +0.2% [-1.9%, +2.1%] | | |


## Read afterwards (not planned before the run)

- Found by the page rule and at least one text rule: agrees on 79% of table cases [73%, 86%] and
  90% of text cases [83%, 95%]. Against the page rule alone: +3.1 points [-3.0, +8.2] on tables,
  +1.2 [-0.1, +2.5] on text.
- Saying "found" every time agrees on 66% of table cases and 86% of text cases.
- The page rule says found and the answer is wrong in 22% of all table cases, 10% of text cases.
- Marked table evidence alone was answered correctly in 38%, and 25 of 50 replies were NOT FOUND.
  The evidence is often a bare table row without its column headings.
- Claude read all 225 grades the model gave. One was clearly wrong (a list of ten dates accepted
  for one date) and about five could go either way. No person has checked them yet.
