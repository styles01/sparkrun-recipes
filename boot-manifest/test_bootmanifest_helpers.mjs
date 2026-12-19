import { readFileSync } from "node:fs";
import { execSync } from "node:child_process";

// Extract the two helper functions from the real LlmProbe.js and unit-test
// them against a synthetic manifest (order #12 acceptance checks).

const src = readFileSync(new URL("./LlmProbe.js", import.meta.url), "utf8");
const start = src.indexOf("/**\n * BOOT-MANIFEST");
const end = src.indexOf("function resolveLlamaLogPath");
if (start < 0 || end < 0 || end <= start) throw new Error("helpers not found in LlmProbe.js");
const code = src.slice(start, end).replace(/HOST_ROOT/g, '"/host/root"');

const manifest = {
  served_names: ["dsv41", "DeepSeek-4.1-Flash", "DeepSeek-4.1-Flash-Ablit", "vision"],
  model: {
    human_name: "DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw UNCENSORED (dealignai) + estate ablit overlays",
    short_label: "DS-V4.1-1017-2.9bpw UNCENSORED",
    serving_path: "/home/jaita/models/dsv41-ablit-tree",
    sha: { "config.json": "79d1464f021c" },
  },
};

const ctx = { readFileSync, process: { env: {} } };
// stub readFileSync to serve the synthetic manifest instead of a real file
ctx.readFileSync = (p) => {
  if (String(p).includes("current-boot-manifest")) return JSON.stringify(manifest);
  return readFileSync(p);
};
const fns = new Function("readFileSync", "execSync", "process", `"use strict";\n${code}\nreturn { bootManifestDisplayName };`)(ctx.readFileSync, execSync, ctx.process);
const dn = fns.bootManifestDisplayName;

let pass = 0, fail = 0;
const check = (name, got, want) => {
  const ok = got === want || (want === "@nonnull" && got) || (want === "@null" && got == null);
  if (ok) { pass++; console.log(`PASS ${name} -> ${got}`); }
  else { fail++; console.log(`FAIL ${name}: got ${JSON.stringify(got)}`); }
};

check("path match full", dn({ modelPath: "/home/jaita/models/dsv41-ablit-tree", servedName: null }),
  "DS-V4.1-1017-2.9bpw UNCENSORED [79d1…]");
check("served-name match", dn({ modelPath: null, servedName: "dsv41" }),
  "DS-V4.1-1017-2.9bpw UNCENSORED [79d1…]");
check("modelId match", dn({ modelPath: null, servedName: null, modelId: "DeepSeek-4.1-Flash-Ablit" }),
  "DS-V4.1-1017-2.9bpw UNCENSORED [79d1…]");
check("basename-only match", dn({ modelPath: "/home/jaita/MODELS/dsv41-ablit-tree", servedName: null }),
  "DS-V4.1-1017-2.9bpw UNCENSORED [79d1…]");
check("no match -> null", dn({ modelPath: "/home/jaita/models/other-pack", servedName: "someother" }), "@null");
check("short_label missing -> human_name", (() => {
  const m2 = { served_names: ["x"], model: { human_name: "Human Name", sha: {} } };
  ctx.readFileSync = () => JSON.stringify(m2);
  const f2 = new Function("readFileSync", "execSync", "process", `"use strict";\n${code}\nreturn { bootManifestDisplayName };`)(ctx.readFileSync, execSync, ctx.process);
  return f2.bootManifestDisplayName({ modelPath: null, servedName: "x" });
})(), "Human Name");
check("no label -> null", (() => {
  const m3 = { served_names: ["x"], model: { sha: {} } };
  ctx.readFileSync = () => JSON.stringify(m3);
  const f3 = new Function("readFileSync", "execSync", "process", `"use strict";\n${code}\nreturn { bootManifestDisplayName };`)(ctx.readFileSync, execSync, ctx.process);
  return f3.bootManifestDisplayName({ modelPath: null, servedName: "x" });
})(), "@null");

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
