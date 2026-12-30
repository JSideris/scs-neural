# SCS Neural — Static Project Website Spec

> **Status:** Spec only. Do **not** build the site in this PR. Operator will orchestrate builds later.
>
> **Model:** Gearbox 2D gold standard — clean, fast, static multi-page Vite site with plain HTML/CSS/TS, `base: './'`, relative asset paths. **Not** an overbuilt SPA / Gearbox 3D-style app shell.
>
> **Package:** `scs-neural@0.3.0` (ISC) · Author: Joshua Sideris · Built on `simple-compute-shaders@^0.3.1`

---

## 0. Readiness Verdict (Deliverable 1 Summary)

### Recommendation: **Include after a targeted polish pass**

`scs-neural` is **not** too underdeveloped to feature on the personal site, and its architecture is **not** a fundamental dead end. The performance-over-DX design (ping-pong buffers, flat `Float32Array` IO, direct WGSL via SCS) is intentional and coherent. The Ant Warfare / Flappy Bird / Color Inversion demos are real showcase material.

However, shipping a Gearbox 2D–quality project site against **today’s** `main` would oversell the library. Treat the public framing as **experimental 0.x** and complete the polish list below before Operator builds the site (or gate marketing claims until they land).

**Do not Exclude.** The MaxPool2D-in-GA gap, flat-buffer IO, and SCS coupling are incomplete features / deliberate tradeoffs — not architectural limits that make the project unworthy of the portfolio next to Gearbox 2D, SCS, WGSL+, and Gearbox 3D.

**Do not Include as-is** if the site will imply production readiness, full CNN neuroevolution parity, or verified throughput numbers. Evidence below.

### Evidence snapshot (file-level)

| Area | Finding | Evidence |
|------|---------|----------|
| Maturity | Single ~1.6k-line core class; v0.3.0 on npm; ~14 commits; demos carry most of the “product” weight | `src/neural-network.ts`, `package.json` `"version": "0.3.0"`, git history |
| Tests | **Zero** unit/integration/shader tests | No `*.test.*`, no `vitest`/`jest`, no `test/` |
| CI/CD | **None** | No `.github/workflows/` (contrast: `simple-compute-shaders` has CI + Vitest) |
| TypeScript | `strict: true` — good; several `as any` casts on layer configs | `tsconfig.json`, `src/neural-network.ts` |
| GPU lifecycle | **No** `dispose()` / `destroy()` on `NeuralNetwork`; genetic re-init replaces buffers without freeing old ones | Class ends at `evaluatePopulation`; SCS `ShaderBuffer.dispose()` exists upstream but is never called |
| GA MaxPool2D | Documented and real: GA path handles Dense / Conv2D / Flatten only | `evaluatePopulation` switch; README “Limitations”; Ant Warfare omits MaxPool by design |
| Stubbed API | `TrainOptions.momentum` / `weightDecay` unused; `returnLoss` / `targets` unused; `losses` always `null`; `loss-genetic.compute.wgsl` imported but never wired | `src/types.ts`, `evaluatePopulation` return, unused import line 10 |
| Softmax (GA) | Genetic dense/conv shaders treat `activation_type == 4` as linear; Ant Warfare works around via argmax-on-logits | `forward-pass-genetic.compute.wgsl`, `examples/.../AntWarfare/index.tsx` comment |
| Package hygiene | React / `react-dom` / `react-chartjs-2` / `react-router-dom` / `lucide-react` sit in `dependencies` (examples-only; library publish graph should keep only `simple-compute-shaders`). `chart.js` is already in `devDependencies`. Syncing `package-lock.json` root `version` from `0.2.0` to match `package.json` `0.3.0` is R4 hygiene. Stale `dist-examples/` and `.cursor/debug.log` are tracked; `repository.url` uses `joshuasideris/scs-neural` while GitHub owner is `JSideris` | `package.json`, `package-lock.json`, `git ls-files` |
| Performance claims | README claims GPU-resident training / parallel GA; true for dispatch loops, but every `train` / `evaluatePopulation` still packs and uploads host `Float32Array`s each call — no published reproducible benchmarks | `train`, `evaluatePopulation`, no `benchmarks/` |

### Targeted polish pass (exact gaps before site launch)

1. **Add `NeuralNetwork.dispose()`** — destroy/dispose all `StorageBuffer` / `UniformBuffer` / `ComputeShader` instances (SCS already exposes `dispose()`); call it from example unmount paths.
2. **Fix genetic buffer re-init leaks** — dispose previous genetic assets when `populationSize` / `batchSize` change in `evaluatePopulation`.
3. **Either implement or remove stubbed options** — wire `returnLoss` + `loss-genetic.compute.wgsl` + `targets`, **or** delete `momentum`, `weightDecay`, `returnLoss`, `targets` from public types and stop importing the unused shader.
4. **Document Softmax-on-GA honestly** (and optionally add a genetic softmax pass); keep the argmax-on-logits note in examples.
5. **MaxPool2D GA** — implement genetic max-pool forward **or** keep the hard limitation and surface it prominently on Architecture / GA docs / API Reference (already partially in README).
6. **Minimal automated tests + CI** — at least: layer shape validation, init methods, and a CPU-side packing/shape test; GitHub Actions `npm ci` + `tsc --noEmit` + tests (WebGPU GPU tests optional / browser-gated).
7. **Package cleanup** — move React / `react-dom` / `react-chartjs-2` / `react-router-dom` / `lucide-react` to `devDependencies` (`chart.js` is already there); bump `package-lock.json` so its root `version` matches `package.json` (`0.3.0`) before any `npm ci` workflow; stop tracking `dist-examples/` and `.cursor/debug.log`; fix `repository.url` / `bugs.url` / `homepage` to `https://github.com/JSideris/scs-neural`.
8. **Benchmarks harness** — add reproducible WebGPU scripts the site’s `benchmarks.html` can run (see §3.4); do not invent numbers until measured.
9. **Site framing** — badge / copy: “Experimental 0.x · WebGPU required · Chrome/Edge recommended”; never claim Adam/optimizers, Dropout, BatchNorm, or MaxPool-in-GA until they exist.

### Architectural strengths (keep and teach on the site)

- Clear “performance over DX” philosophy matching the SCS family narrative.
- Real WGSL kernels for dense forward/backprop, Conv2D forward/backprop, MaxPool2D forward/backprop, softmax, MSE/CE loss (with CE+softmax shortcut in `prepare-delta`).
- Ping-pong activation buffers for inference; per-layer training activation/z buffers for backprop.
- Parallel population evaluation path used by Flappy Bird and Ant Warfare (Conv2D + Dense + Flatten).
- Early stopping + weight snapshot restore in `train`.
- Numerical hygiene in places: sigmoid clamp, softmax max-subtraction, CE log clamp, atomic loss via `LOSS_MULTIPLIER`.

### Real limitations (document, do not paper over)

- Flat `Float32Array` host IO — caller owns shapes; no tensor API.
- Training batch size fixed at construct time; short final batches padded by repeating samples.
- Optimizer is plain SGD (`update-parameters.compute.wgsl`); momentum/weightDecay are type ghosts.
- Loss reduced through `atomic<u32>` quantization (`LOSS_MULTIPLIER = 10000`) — precision loss for tiny losses.
- Tight coupling to `simple-compute-shaders` bind-group layout model (named bind groups per layer).
- No CPU fallback; WebGPU is mandatory (`Shader.initialize()`).
- Genetic path does not run MaxPool2D or Softmax kernels.

---

## 1. Goals & Non-Goals

### Goals

- A **static** multi-page project site that presents SCS Neural honestly as an experimental WebGPU neural library in Josh’s stack (alongside Gearbox 2D, Gearbox 3D, Simple Compute Shaders, WGSL+).
- Mirror **Gearbox 2D** structure: `site/index.html`, `site/documentation.html` + `docs/*.md`, `site/showcase.html` + examples, `site/benchmarks.html` + benchmarks, `llms.txt`, relative `base: './'`.
- All API docs and snippets grounded in **actual** exports from `src/index.ts` / `src/types.ts` / `NeuralNetwork` methods.

### Non-Goals

- Do **not** build a React Router marketing SPA (examples app may stay React; the **marketing site** must stay plain HTML/CSS/TS like Gearbox 2D).
- Do **not** invent APIs, optimizers, layers, or benchmark numbers.
- Do **not** ship the site until readiness prerequisites (§7) are met or explicitly waived in copy.

---

## 2. Technical Architecture (Site)

### Stack (match Gearbox 2D)

| Concern | Choice |
|---------|--------|
| Bundler | Vite |
| `base` | `'./'` (GitHub Pages / nested path safe) |
| Root | `site/` (marketing) separate from library `src/` and demo `examples/` |
| Pages | Multi-page `rollupOptions.input`: `index`, `documentation`, `showcase`, `benchmarks` |
| Docs | Markdown under `docs/` loaded via `import.meta.glob("…?raw")` into `documentation.html` |
| Language | Plain HTML + CSS + TypeScript modules — **no** React on marketing pages |
| Library import | Vite alias `scs-neural` → `../src/index.ts` for live demos/benchmarks |
| Deploy | Static `dist/site` (or equivalent); optional GitHub Pages |

### Proposed Vite sketch (Operator implements later)

```ts
// vite.site.config.ts (illustrative — not created by this PR)
import { defineConfig } from "vite";
import { resolve } from "path";

export default defineConfig({
	root: "site",
	base: "./",
	build: {
		rollupOptions: {
			input: {
				main: resolve(__dirname, "site/index.html"),
				showcase: resolve(__dirname, "site/showcase.html"),
				documentation: resolve(__dirname, "site/documentation.html"),
				benchmarks: resolve(__dirname, "site/benchmarks.html"),
			},
		},
		outDir: "../dist/site",
		emptyOutDir: true,
	},
	resolve: {
		alias: {
			"scs-neural": resolve(__dirname, "src/index.ts"),
		},
	},
});
```

### Suggested `package.json` scripts (later)

- `"site": "vite --config vite.site.config.ts"`
- `"site:build": "node scripts/generate-llms-txt.js && vite build --config vite.site.config.ts"`
- Keep existing `"dev"` / `"build"` / `"build:examples"` for the React examples app.

### Repo layout after Operator build (target)

```
docs/                          # Markdown consumed by documentation.html
  structure.md
  installation.md
  architecture.md
  layers-and-activations.md
  supervised-backpropagation.md
  parallel-genetic-algorithms.md
  api-reference.md
  browser-support.md
  roadmap/website-spec.md      # this file
site/
  index.html
  documentation.html
  showcase.html
  benchmarks.html
  styles/
  utils/markdown.ts            # port/adapt from Gearbox 2D pattern
  examples/                    # showcase runners (TS), not the React app
  benchmarks/                  # reproducible benches
  public/llms.txt
src/                           # library (unchanged role)
examples/                      # existing React demos (can deep-link or embed)
```

---

## 3. Page Specs

### 3.1 Homepage — `site/index.html`

**One composition / hero budget (Gearbox 2D style):**

1. **Brand:** `SCS Neural` as hero-level signal (not nav-only).
2. **One headline** — e.g. performance-first WebGPU neural nets (not a DX framework).
3. **One supporting sentence** — ping-pong buffers, flat `Float32Array` IO, WGSL via `simple-compute-shaders`.
4. **CTA group** — Get started → `documentation.html#installation`; Explore examples → `showcase.html`; npm install copy button.
5. **Dominant visual** — live or recorded preview of Ant Warfare **or** Color Inversion training (full-bleed hero canvas/background — not a card collage).

**Below the fold (separate sections, one job each):**

- **Philosophy** — Performance over DX (buffer swapping, minimized host↔device sync intent).
- **What it does** — Dense + Conv2D + MaxPool2D + Flatten; SGD backprop; parallel GA evaluation.
- **Quick-start snippet** — must match real API:

```ts
import { NeuralNetwork, ActivationType, LayerType } from "scs-neural";

const nn = new NeuralNetwork({
	layers: [
		{ type: LayerType.INPUT, shape: [3] },
		{ type: LayerType.DENSE, size: 12 },
		{ type: LayerType.DENSE, size: 3 },
	],
	trainingBatchSize: 10,
	testingBatchSize: 1,
	hiddenActivationType: ActivationType.RELU,
	outputActivationType: ActivationType.LINEAR,
});

await nn.initialize("xavier");
const output = await nn.forwardPass(new Float32Array([0.2, 0.5, 0.8]));
```

- **Honest status strip** — Experimental 0.x · WebGPU required · MaxPool2D not in GA eval · No CPU fallback.
- **Footer** — ISC License, GitHub `JSideris/scs-neural`, npm `scs-neural`, author links; sibling project links (SCS, WGSL+, Gearbox 2D) as text links only.

**Nav:** Home · Documentation · Examples · Benchmarks · GitHub · npm.

### 3.2 Documentation — `site/documentation.html` + `docs/*.md`

Sidebar driven by `docs/structure.md` (Gearbox 2D pattern: categories + `` `file.md`: Title `` entries). Hash routes `#installation`, etc.

#### Required `docs/structure.md` outline

```markdown
## Getting Started
- `installation.md`: Installation
- `browser-support.md`: Browser Support & WebGPU

## Architecture
- `architecture.md`: Ping-Pong Buffers & GPU-Resident Training
- `layers-and-activations.md`: Layers & Activations

## Training
- `supervised-backpropagation.md`: Supervised Backpropagation
- `parallel-genetic-algorithms.md`: Parallel Genetic Algorithms

## Reference
- `api-reference.md`: API Reference
```

#### Content rules (grounded in code)

**Installation (`docs/installation.md`)**

- `npm install scs-neural`
- Peer reality: depends on `simple-compute-shaders@^0.3.1`; requires browser with WebGPU.
- Init: `await nn.initialize("xavier" | "he" | "uniform" | "zero")` after `new NeuralNetwork(...)`.
- Note: `Shader.initialize()` is invoked inside `NeuralNetwork.initialize` via SCS.

**Architecture (`docs/architecture.md`)**

- Ping-pong: `testActivationsBufferA` / `testActivationsBufferB` for inference; per-layer `trainingDataBuffers` for train mode; error ping-pong `errorGradientsABuffer` / `errorGradientsBBuffer`.
- Flat `Float32Array` IO — shapes are caller-defined; Conv/Pool tensors are HWC `[h, w, c]` per sample, with batch as a separate dispatch dimension.
- Shaders live in `src/shaders/*.compute.wgsl`.
- “GPU-resident” means layer weights/activations stay in storage buffers across dispatches within a pass; **host still uploads** batch inputs/targets/population weights each `train` / `evaluatePopulation` call — say this explicitly.

**Layers & Activations (`docs/layers-and-activations.md`)**

| `LayerType` | Config fields (actual) | Notes |
|-------------|------------------------|-------|
| `INPUT` | `shape: number[]` | First layer required |
| `DENSE` | `size`, optional `activation` | |
| `CONV2D` | `kernelSize`, `filters`, optional `stride`, `padding`, `activation` | Output size validated |
| `MAXPOOL2D` | `poolSize`, optional `stride` | Backprop OK; **not** in GA eval |
| `FLATTEN` | (none) | Copy kernel |

| `ActivationType` | Value |
|------------------|-------|
| `RELU` | 0 |
| `SIGMOID` | 1 |
| `LINEAR` | 2 |
| `TANH` | 3 |
| `SOFTMAX` | 4 |

- Defaults: `hiddenActivationType` / `outputActivationType`; per-layer `activation` overrides; Flatten/MaxPool forced LINEAR for delta prep.
- Softmax + CE shortcut exists in supervised path (`prepare-delta.compute.wgsl`); genetic path does not run the softmax shader.

**Supervised Backpropagation (`docs/supervised-backpropagation.md`)**

- API: `await nn.train({ inputActivations, targetActivations, epochs?, learningRate?, earlyStoppingPatience?, earlyStoppingMinDelta?, progressCallback? })`.
- Loss: MSE if output ≠ softmax; Cross-Entropy if output activation is Softmax.
- Optimizer: SGD only (`parameters -= learning_rate * gradients`).
- **Do not document** `momentum` / `weightDecay` unless implemented.
- Early stopping restores best snapshot when patience exceeded.
- Short batches padded by repeating last sample — document the bias implication.

**Parallel Genetic Algorithms (`docs/parallel-genetic-algorithms.md`)**

- API:

```ts
const { activations, losses } = await nn.evaluatePopulation({
	populationSize: P,
	batchSize: B,
	weights,  // Float32Array[][]  [layerIndex>0][genomeIndex]
	biases,   // Float32Array[][]  [layerIndex>0][genomeIndex]
	inputs,   // Float32Array[]    [genomeIndex] length P; each length B * inputSize
	returnActivations: true,
});
// Today: losses is always null unless/until returnLoss is implemented
```

- Supported layers in GA: **Dense, Conv2D, Flatten**.
- **Explicit limitation:** `MAXPOOL2D` is **not** evaluated in `evaluatePopulation` (silent skip — networks with MaxPool in GA will produce wrong activations). Shape Classifier uses MaxPool for supervised CNN only; Ant Warfare uses Conv→Flatten→Dense (no MaxPool) for neuroevolution.
- Softmax on GA: shaders fall through to identity; demos may argmax logits.
- Population buffers reallocated when `P` or `B` changes (leak until dispose polish).

**API Reference (`docs/api-reference.md`)**

Document **only** real public surface from `src/index.ts`:

- `NeuralNetwork` — constructor(`NeuralNetworkOptions`), `initialize`, `resetParameters`, `forwardPass`, `train`, `evaluatePopulation`, getters `inputSize` / `outputSize`, field `layers`
- Enums: `ActivationType`, `LayerType`
- Types: `LayerConfig` union, `NeuralNetworkOptions`, `TrainOptions`, `EvaluatePopulationOptions`
- `InitializationMethods` — `initXavier`, `initHe`, `initUniform`, `initZero`, `randomArray`

Until polish item 3 / R2 lands, document **implemented** `TrainOptions` fields only (`inputActivations`, `targetActivations`, `learningRate`, `epochs`, `earlyStoppingPatience`, `earlyStoppingMinDelta`, `progressCallback`). Omit stubbed `momentum` and `weightDecay` even though they currently appear on the type. Document implemented `EvaluatePopulationOptions` fields only (`populationSize`, `batchSize`, `weights`, `biases`, `inputs`, `returnActivations`). Omit unused `targets` and `returnLoss`; today `evaluatePopulation` always returns `losses: null`. If those APIs are implemented later, expand the page to match the updated types.

Omit unpublished internals (shader fields, layout helpers).

**`site/public/llms.txt`**

- Short project summary + links to documentation hashes + explicit limitations (MaxPool GA, WebGPU-only, SGD-only, experimental 0.x).
- Optional `llms-full.txt` generated from concatenated `docs/*.md` (Gearbox 2D `scripts/generate-llms-txt.js` pattern).

### 3.3 Examples — `site/showcase.html` + `site/examples/`

Static showcase page listing three demos (README names). Prefer lightweight canvas/TS ports **or** iframes into the existing Vite React examples app — Operator chooses, but marketing chrome stays non-React.

| Demo | Source of truth | What to show | Training mode |
|------|-----------------|--------------|---------------|
| **Ant Warfare** | `examples/examples/AntWarfare/` | Two colonies; real net is INPUT `[7,7,23]` → Conv2D 16×3 ReLU → Flatten → Dense 64 ReLU → Dense 5 (declared Softmax). GA path treats that head as linear; demo takes argmax over the returned logits. Optional supervised pretraining uses `train` (Softmax + CE) | `evaluatePopulation` + `train` pretrain |
| **Flappy Bird GA** | `examples/examples/FlappyBird/` | Dense net population playing Flappy | `evaluatePopulation` |
| **Color Inversion** | `examples/examples/ColorPicker.tsx` | Supervised RGB→inverted RGB | `train` + `forwardPass` |

Also mention **Shape Classifier** (`ShapeClassifier.tsx`) in docs as the MaxPool2D + Softmax supervised CNN example — optional fourth showcase card, clearly labeled “backprop CNN (includes MaxPool2D)”.

Each showcase entry needs: short description, WebGPU gate message, link to source path, controls (start/stop/reset) when interactive.

### 3.4 Benchmarks — `site/benchmarks.html` + `site/benchmarks/`

**Purpose:** Reproducible WebGPU throughput numbers users can run locally — not marketing fiction.

**Required scenarios (implement as TS modules):**

1. **Forward throughput** — fixed Dense net; timed `forwardPass` over N iterations; report samples/sec.
2. **Backprop throughput** — timed `train` epochs on synthetic data; report samples/sec and ms/epoch.
3. **Population eval throughput** — timed `evaluatePopulation` for given `P` / architecture (Dense and Conv2D variants); report genomes/sec.

**Honest notes (mandatory UI copy):**

- Requires `navigator.gpu`; show clear unsupported state (no silent blank page).
- No WebGL/CPU fallback in the library.
- Chrome / Edge recommended; Safari WebGPU support varies by version/OS — state as “check current browser WebGPU status,” don’t invent compatibility matrices.
- First-run shader compilation can dominate; warm-up iterations required before timing.
- Results are device-specific; never hard-code a “official” GFLOPS claim in static HTML.

Until harness exists, `benchmarks.html` may ship as a “Coming with polish pass” page that still explains methodology — do not display fake charts.

### 3.5 Licensing & Metadata

Match **actual** files:

| Field | Value |
|-------|-------|
| License | **ISC** (`LICENSE`, Copyright (c) 2026 Joshua Sideris) |
| npm name | `scs-neural` |
| version | `0.3.0` (update site copy when version bumps) |
| description | “A WebGPU-powered neural network library built on simple-compute-shaders.” |
| author | Joshua Sideris |
| keywords | webgpu, neural-network, genetic-algorithm, machine-learning, deep-learning |
| Correct GitHub | `https://github.com/JSideris/scs-neural` |
| npm | `https://www.npmjs.com/package/scs-neural` |

Footer and docs must say ISC (not MIT). Dependency SCS is MIT — mention only if discussing stack licenses.

---

## 4. Visual Design System

Aligned with Gearbox 2D’s technical aesthetic **without** cloning Gearbox branding wholesale, and avoiding generic AI-portfolio clichés (no purple-on-white default, no cream+terracotta, no broadsheet).

### Direction

- **Mood:** Dense compute / terminal-adjacent, high contrast, technical — “GPU buffers and WGSL,” not consumer ML SaaS.
- **Brand first:** Wordmark `SCS Neural` dominates hero; subtitle carries the philosophy.
- **Atmosphere:** Deep graphite/near-black base with subtle grid or buffer-stripe pattern; cool accent (cyan/teal or amber — pick one accent family and stick to it). Prefer CSS variables.
- **Typography:** Expressive pairing (e.g. a tight geometric display + a readable grotesque or monospace for code). Avoid Inter/Roboto/Arial as the identity fonts.
- **Motion (2–3 intentional):** hero preview fade-in; CTA underline/border transition; optional loss-curve draw on Color Inversion embed. No particle noise, no glow spam.
- **Cards:** Default none on hero. Showcase/benchmark listings may use interactive containers only where needed.
- **Responsive:** First viewport readable on mobile; sidebar docs collapse like Gearbox 2D `documentation.html`.

### CSS variables (illustrative)

```css
:root {
	--bg-deep: #0a0c10;
	--bg-surface: #12161e;
	--text-main: #e8eef7;
	--text-muted: #9aa8bc;
	--accent: #3ecfbf;
	--accent-dim: #1f6f68;
	--border: #243044;
	--code-bg: #0d1117;
	--font-display: "…";
	--font-body: "…";
	--font-mono: "Fira Code", ui-monospace, monospace;
}
```

---

## 5. CI/CD (for the site + library hygiene)

Mirror sibling maturity (`simple-compute-shaders` CI):

1. **Library workflow** — on PR/push: `npm ci` → `npx tsc --noEmit` → `npm test` (once tests exist) → `npm run build` (lib mode). Syncing `package-lock.json` root `version` to `package.json` `0.3.0` is part of R4 hygiene (today the lockfile is still `0.2.0`).
2. **Site workflow** — `npm run site:build`; upload artifact / deploy Pages.
3. **Optional** — Playwright smoke: homepage loads; documentation hash navigation; WebGPU benches skipped on CI agents without GPU (document skip).
4. **Do not** commit built `dist/` / stale `dist-examples/` once site pipeline exists.

---

## 6. Acceptance Criteria (Operator)

Operator may mark the website build complete only when:

1. [ ] Multi-page Vite site with `base: './'` builds to static assets without React on marketing pages.
2. [ ] `index.html`, `documentation.html`, `showcase.html`, `benchmarks.html` all linked and mobile-usable.
3. [ ] Docs cover Installation, Architecture, Layers & Activations, Supervised Backprop, Parallel GA (with MaxPool2D limitation), API Reference — **no invented APIs**.
4. [ ] Showcase features Ant Warfare, Flappy Bird GA, Color Inversion; WebGPU failure is user-visible.
5. [ ] Benchmarks page either runs reproducible harnesses or clearly states “not measured yet” with methodology — **no fake numbers**.
6. [ ] License/metadata match ISC + `package.json`; GitHub links use `JSideris/scs-neural`.
7. [ ] `llms.txt` present and accurate on limitations.
8. [ ] Readiness prerequisites (§7) satisfied **or** site copy still labels the project Experimental 0.x and lists open gaps.

---

## 7. Readiness Prerequisites (link to Deliverable 1)

Before treating the site as “launch,” complete or consciously waive:

| ID | Prerequisite | Blocking for |
|----|--------------|--------------|
| R1 | `NeuralNetwork.dispose()` + genetic re-init cleanup | Long-running showcase pages |
| R2 | Remove or implement stubbed `momentum` / `weightDecay` / `returnLoss` / `targets` | API Reference honesty |
| R3 | Tests + CI smoke (`tsc`, unit tests, lib build) | Trust / sibling parity with SCS |
| R4 | Package hygiene (move examples-only React/lucide deps out of `dependencies`; sync `package-lock.json` version with `package.json`; fix `repository.url`; untrack `dist-examples` / `.cursor/debug.log`) | npm/docs accuracy |
| R5 | Softmax-on-GA documented (and optionally fixed) | Ant Warfare docs accuracy |
| R6 | MaxPool2D GA: implement **or** hard-document + consider throwing if MaxPool present in `evaluatePopulation` | Avoid silent wrong answers |
| R7 | Benchmark harness exists before publishing numeric claims | Benchmarks page |

**Waive policy:** Site may ship earlier with prominent Experimental framing and gaps listed on Architecture + homepage status strip. Do not waive R2/R6 silence — wrong or ghost APIs must not appear as supported.

---

## 8. Out of Scope for v1 Site

- Blog, account systems, cloud training.
- TensorBoard-style dashboards.
- Documenting future layers (BatchNorm, Dropout, RNN, Adam, etc.).
- Rewriting the library into a tensor framework.
- Gearbox 3D–style heavyweight app shell.

---

## 9. Operator Handoff Checklist

1. Read this spec + current `README.md` + `src/types.ts` before writing docs copy.
2. Diff public API against `src/index.ts` the day of build — types may change during polish.
3. Prefer copying Gearbox 2D’s `documentation.html` markdown loader / sidebar behavior over inventing a new docs UX.
4. Keep marketing site and React `examples/` app separable (two Vite entrymodes is fine).
5. When polish PRs land, update §0 readiness table and uncheck blockers in §6–§7.
