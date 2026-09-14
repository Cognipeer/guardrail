/**
 * Verifies the JS package (onnxruntime-node, bundled model) matches the
 * training repo's native PyTorch CharCNNGuardrail, via a fixture dumped by
 * scripts/generate_parity_fixture.py (packages/python/tests/test_parity.py
 * separately verifies the Python package the same way).
 *
 *   node test/parity.js
 */
const fs = require("fs");
const path = require("path");
const assert = require("assert");

const { Guardrail } = require("../src/index.js");

const FIXTURE_PATH = path.join(__dirname, "parity_fixture.json");
const TOLERANCE = 1e-4;

async function main() {
  const fixture = JSON.parse(fs.readFileSync(FIXTURE_PATH, "utf-8"));
  const g = await Guardrail.load();

  assert.deepStrictEqual(g.categories, fixture.categories, "category order mismatch");

  const texts = fixture.examples.map((e) => e.text);
  const probs = await g.predictProba(texts);

  let maxDiff = 0;
  fixture.examples.forEach((ex, i) => {
    ex.scores.forEach((expected, j) => {
      const diff = Math.abs(expected - probs[i][j]);
      if (diff > maxDiff) maxDiff = diff;
    });
  });
  console.log(`max |native(pytorch) - js(onnxruntime)| over ${texts.length} examples: ${maxDiff.toExponential(2)}`);
  assert.ok(maxDiff < TOLERANCE, `JS package diverges from native CharCNNGuardrail (max diff ${maxDiff})`);

  for (const cat of fixture.categories) {
    assert.ok(Math.abs(fixture.thresholds[cat] - g.thresholds[cat]) < 1e-9, `threshold mismatch for ${cat}`);
  }

  console.log("OK: JS package matches native PyTorch CharCNNGuardrail within tolerance.");
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
