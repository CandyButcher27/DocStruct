import assert from "node:assert/strict";
import { test } from "node:test";
import { parse } from "./index.js";

const content = "BT /F1 24 Tf 72 720 Td (Results) Tj /F1 11 Tf 0 -40 Td (The margin rose to 42 percent in the third quarter.) Tj ET";
const pdf = Buffer.from(`%PDF-1.4
1 0 obj <</Type/Catalog/Pages 2 0 R>> endobj
2 0 obj <</Type/Pages/Kids[3 0 R]/Count 1>> endobj
3 0 obj <</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>> endobj
4 0 obj <</Length ${content.length}>> stream
${content}
endstream endobj
5 0 obj <</Type/Font/Subtype/Type1/BaseFont/Helvetica>> endobj
trailer <</Root 1 0 R>>
`);

test("bytes give the same chunks twice", async () => {
  const [a, b] = [await parse(pdf), await parse(pdf)];
  assert.match(a.chunks.map((c) => c.content).join(" "), /42 percent/);
  assert.deepEqual(a.chunks, b.chunks);
});

test("structure and text", async () => {
  const [s, t] = await Promise.all([parse(pdf, { format: "structure" }), parse(pdf, { format: "text" })]);
  assert.ok(s.elements.length && Array.isArray(s.relations));
  assert.match(t, /Results/);
});

test("errors", async () => {
  await assert.rejects(parse(Buffer.from("no pdf")), /PDF/i);
  await assert.rejects(parse(pdf, { format: "xml" }), TypeError);
  await assert.rejects(parse(pdf, { python: "no-such-python" }), /Install uv/);
});
