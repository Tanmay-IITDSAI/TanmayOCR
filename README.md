# TanmayOCR: E-HAR handwritten answer-script transcription (Chandra + ELLMW experiments)

Local implementation of the two supplied E-HAR proposals, with reusable Python
modules and [an executable notebook](E_HAR_Experiments.ipynb).

Prepared by **Tanmay Kumar Shrivastava**.

> Student answer scripts, reference transcriptions, model checkpoints and outputs are private and
> are **not** in this repository. Commands that use `sample_script.pdf` expect your own scanned
> answer script under that name. The accuracy figures below were measured locally on those files.

## Production path: Chandra alone (PDF or ZIP in → ZIP of transcripts out)

ELLMW does not improve on Chandra for these scripts (see the ELLMW section
below), so transcription uses Chandra alone. Measured against a draft verbatim
reference of the sample's handwritten answers (`references/sample_answers.draft.json`,
356 words; assistant-made, `verified=false`, needs confirmation by a human):

| Metric (answers only, case/punctuation-insensitive) | Chandra |
|---|---|
| Word accuracy | **94.7%** (WER 0.053) |
| Character error rate | 0.036 |
| Per page WER | p1 0.040 · p2 0.025 · p3 0.115 |

Known Chandra error types to check when reviewing:
- **Invented content:** "Act. Law was" became "Act, 1929 was".
- **Spelling normalised:** "their"→"there", "differenciate"→"differentiate", "Budhism"→"Buddhism".
- **Misread names:** "Savitri"→"Sanitri", "JYOTIRAO"→"JYOTIBAO", "Mamtaz"→"Mamtaaz".
- **Misread dates:** "29.1.25"→"20.1.25".

### Second test set: 19 scripts, 66 pages (`Papers/`)

All 19 scripts were transcribed, with no failures (`outputs/transcripts/papers_v2.zip`). Ten
pages, one each from ten different students, were scored against a draft
verbatim reference (`references/papers_sample.draft.json`, 983 words, again assistant-made
and `verified=false`). Answers only; printed form text, "Page - N" and stamp numbers are excluded:

| Metric | Chandra |
|---|---|
| Word accuracy (verbatim; student misspellings count as errors) | **92.7%** (WER 0.073) |
| Word accuracy when Chandra's spelling corrections are accepted ("catched"→"caught", "throught"→"through") | **93.9%** (WER 0.061) |
| Character error rate | 0.040 |
| Per-page WER range | 0.024 – 0.132 |

The remaining errors are struck-out words that Chandra did not mark as deleted,
misread proper names ("Parvati"→"Rannoti") and inserted words written above the line.
Mirror-image bleed-through from the reverse side was not transcribed.

### Robustness

- **Sideways scans:** pages whose ink runs in columns (3 of 66 here) are turned upright.
  The direction comes from Chandra's own reading order, not from re-reading the rotated
  page: Chandra reads upside-down text almost as well as upright text, so comparing
  readings would pick the wrong way up. The page images, typed PDF and searchable text
  layer are all rotated, and the page is flagged for checking.
- **Failed pages:** each page is retried at 75% scale. A page that still fails becomes
  a placeholder with a warning, so one bad page never loses the rest of the batch.
- **Warnings** (shown in the PDFs, .txt/.md, websites and `summary.csv`): rotated page,
  page with no text, low share of English words (< 45%), repeated lines.
- **Clean text:** scanner watermarks ("Scanned with OKEN Scanner", "Scanned by CamScanner")
  are dropped. Old scanner text layers are removed from the searchable PDF. Ordinals are
  joined ("19th", not "19 th"), and circled question numbers become plain digits.
- **Re-runs are free:** raw Chandra output is cached per page.

Adding a "transcribe verbatim, do not correct" instruction to Chandra's prompt
did not help (94.1%), so the trained prompt is kept. Struck-out words are kept
and marked. List markers are never synthesised, because Chandra's `<ol>` merges
"1. / • / 2." into a single list and would otherwise invent wrong question numbers.

```bash
# A single PDF, a folder of PDFs, or a ZIP of PDFs (nested folders are fine; non-PDFs are ignored)
.venv/bin/python transcribe.py class8A.zip --output outputs/transcripts/class8A
# -> outputs/transcripts/class8A.zip, containing class8A_transcripts/:
#    index.html                       offline static website (open after unzipping, no server needed)
#    summary.csv, batch_manifest.json per-script status (unreadable PDFs are listed, not fatal)
#    documents/<script>/<script>_typed.pdf         typed transcript, one page per scanned page
#    documents/<script>/<script>_side_by_side.pdf  scan | transcript, for checking
#    documents/<script>/<script>_searchable.pdf    original scan + invisible selectable text
#    documents/<script>/<script>.txt / .md, pages/*.jpg, manifest.json

# Live website: upload a PDF or ZIP, watch progress, view pages side by side, download the ZIP
.venv/bin/python webapp/server.py                 # http://127.0.0.1:8000 (forward the port in VS Code)
EHAR_PASSWORD=change-me .venv/bin/python webapp/server.py --host 0.0.0.0  # LAN access, password-protected
```

Chandra takes about 27 s per page on the RTX 6000 Ada. The server keeps one model
on the GPU and processes uploads one at a time. Identical uploads are de-duplicated
by SHA-256, and unfinished jobs resume after a restart. Limits: 500 MB per upload,
200 PDFs per ZIP, 2 GB unzipped. Job data is under `outputs/web_jobs/`.

## Deploying the live website

Chandra is a 5B-parameter vision model, so it needs a GPU with at least 24 GB.
There are two ways to deploy:

| Option | Where | How |
|---|---|---|
| **A. All-in-one GPU container** | Hugging Face Space (Docker SDK, GPU hardware), RunPod, any GPU VM | `Dockerfile`, port 7860. Runs Chandra in-process (`EHAR_CHANDRA_METHOD=hf`). |
| **B. Light website + separate GPU model server** | Website on Render (`render.yaml`), Railway, Fly.io, Heroku-style (`Procfile`) or a CPU Space. Model on any GPU host. | Website: `Dockerfile.web` or `requirements-web.txt` (no torch). GPU host: `chandra_vllm` or `docker run --gpus all vllm/vllm-openai:v0.17.0 --model datalab-to/chandra-ocr-2 --served-model-name chandra --max-model-len 18000`. Point the website at it with `EHAR_CHANDRA_METHOD=vllm`, `VLLM_API_BASE=https://<gpu-host>/v1` and `VLLM_API_KEY`. |

```bash
# A, on a GPU machine
docker build -t ehar . && docker run --gpus all -p 7860:7860 -e EHAR_PASSWORD=change-me ehar
# B, website only (any CPU host)
docker build -f Dockerfile.web -t ehar-web . && docker run -p 7860:7860 --env-file .env ehar-web
# B without Docker
pip install -r requirements-web.txt && uvicorn webapp.server:app --host 0.0.0.0 --port $PORT
```

On a Hugging Face Space, add `sdk: docker` and `app_port: 7860` to the Space README front matter.

### Netlify / Vercel (upload page only)

Netlify and Vercel host static pages and short serverless functions. They cannot run
Chandra (a GPU model) or the job queue, which runs for minutes per upload. They can,
however, host the **upload page**, which then talks to the backend running on a GPU host
(option A, or option B's website).

1. Deploy the backend first, on HTTPS (for example `https://ehar-gpu.example.com`), with
   `EHAR_ALLOWED_ORIGINS=https://<your-site>.netlify.app,https://<your-site>.vercel.app`
   (comma-separated front-end origins) and preferably `EHAR_PASSWORD`.
2. **Netlify:** import the GitHub repo. `netlify.toml` sets base directory `frontend`, build
   `node build.mjs` and publish directory `dist`. Add the site environment variable
   `EHAR_API_URL=https://ehar-gpu.example.com`, then deploy.
3. **Vercel:** import the GitHub repo with Framework Preset "Other". `vercel.json` sets build
   `node frontend/build.mjs` and output `frontend/dist`, and `.vercelignore` keeps the Python
   backend out of the upload. Add `EHAR_API_URL` to the Environment Variables, then deploy.

`frontend/build.mjs` copies `webapp/static/index.html` and writes `static/config.js` with
the backend URL. Build locally with `EHAR_API_URL=https://… node frontend/build.mjs`. If a
password is set, the page asks for it once per browser tab and sends it to the
backend. Result links (ZIP, PDFs, static report) open on the backend's own address, where
the browser asks for the same password.

| Variable | Meaning |
|---|---|
| `EHAR_CHANDRA_METHOD` | `hf` (local GPU, default) or `vllm` (remote server) |
| `VLLM_API_BASE`, `VLLM_API_KEY`, `VLLM_MODEL_NAME` | vLLM server URL, key and model name (default `chandra`) |
| `EHAR_PASSWORD` | HTTP Basic-auth password for every page and file (`/healthz` stays open) |
| `EHAR_KEEP_HOURS` | delete jobs older than this many hours (0 = keep) |
| `EHAR_LIST_JOBS` | `1` = every visitor sees all jobs. Default: visitors see only jobs from their own browser |
| `EHAR_DATA_DIR`, `EHAR_MAX_UPLOAD_MB`, `PORT` | storage folder, upload limit, port |
| `EHAR_ALLOWED_ORIGINS` | comma-separated origins of a separately hosted front end (Netlify/Vercel), or `*` |

Answer scripts are personal data. On a public host, set `EHAR_PASSWORD` and
`EHAR_KEEP_HOURS`. Job links are unguessable 96-bit IDs, but they are not a password.
Accuracy above was measured with `hf`; vLLM output can differ slightly. GitHub Pages
can host only the offline static reports (the `index.html` inside a result ZIP). For the
upload page on Netlify or Vercel, see "Netlify / Vercel" above.

## What is and is not reproduced

- **Adaptive variant:** inspect and route each page; an ELLMW-only Route C below
  the configured confidence threshold automatically retries through Chandra.
  Both the first attempt and final result are retained.
- **Layout-first variant:** always use Chandra regions followed by ELLMW.
- Both variants use the same word recognizer, optional local LLM correction,
  spatial reconstruction and evaluation. The supplied PDFs describe variants of
  the same system, not two unrelated pretrained models.
- The supplied ELLMW paper does **not** provide a trained checkpoint, downloadable
  labelled dataset, vocabulary, exact training recipe or fully specified network.
  No author-released ELLMW weights were supplied. This is an **ELLMW-inspired
  reproducible implementation**, not an exact reproduction of its reported scores.
- There is **no replacement recognizer**, cloud OCR, random-weight transcription,
  invented confidence, generated ground truth or claimed 80% accuracy.
- The full Chandra + ELLMW + LLM pipeline has been run end to end on the
  supplied three-page PDF. ELLMW weights come from public IAM pretraining plus
  Chandra-supervised writer adaptation (see below). These are **not** author weights.
- No human reference transcription exists yet, so all sample numbers are
  **agreement with Chandra**, not accuracy. The 80% target is unverified.

## Environment and quick start

Python 3.10+ and a CUDA GPU with sufficient free VRAM are recommended.
The sample was tested on an RTX 6000 Ada 48 GB GPU. The original PDFs are not
modified. Rendering, OCR and correction all stay on the local machine; only
public packages/model weights are downloaded.

```bash
cd "/home/pakdd/github repo/TOM SIR WORK"

# Already created for this delivery. For a fresh installation:
uv venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
# requirements.lock.txt records the exact packages used in the tested environment.

.venv/bin/python -m ipykernel install --user \
  --name ehar-local --display-name "Python (E-HAR)"
```

Open [E_HAR_Experiments.ipynb](E_HAR_Experiments.ipynb), select **Python (E-HAR)**,
and Run All. It reuses the saved sample runs and checkpoints, and creates any
that are missing (IAM pretraining ~17 min, adaptation ~3 min, each hybrid run ~2 min).
On another machine, update the notebook's `PROJECT` directory.

```bash
# Inspect all pages at 300 DPI, or select pages with --pages 1-2.
.venv/bin/python main.py "sample_script.pdf" --mode inspect

# Local Chandra, layout previews and unlabelled word crop templates.
.venv/bin/python main.py "sample_script.pdf" \
  --mode prepare-labels --student-id sample-writer-001 --output outputs/new_sample

# Chandra-only component test, without exporting training word crops.
.venv/bin/python main.py "sample_script.pdf" --mode chandra
```

Runs are stored under `<output>/<PDF-sha256-prefix>/<mode>-<variant>/`.
Existing nonempty runs are **never overwritten**; choose another `--output`.
`--dpi 400` is supported for small handwriting. Page selections are 1-based.
IDs are pseudonyms: use the same ID for all scripts written by the same person.

## Actual sample outputs

The final sample component run is under:

`outputs/sample_run/6a484e97df4740a5/prepare-labels-adaptive/`

It contains:

- `run.json`: source hash, complete configuration, stage status and per-page timing.
- `page_000N/render.png`: flattened, 300-DPI page.
- `page_000N/chandra/transcription.md`: Chandra transcription.
- `page_000N/chandra/chunks.json`: upstream labels and pixel-coordinate boxes.
- `page_000N/layout_preview.png`: candidate text region overlay.
- `page_000N/word_crops/`: proposed word crops; these require manual verification.
- `labels.template.jsonl`: blank labels, not model-generated training targets.
- `regions.review.template.json`: manual handwriting-only region selection.
- `references.template.jsonl`: blank page reference/segmentation annotations.
- `predictions.jsonl`: evaluation-ready **Chandra-only** predictions.
- `adaptation/`: LOPO report, pseudo-label manifest and crops (from `adapt.py`).

Full ELLMW pipeline runs: `outputs/iam_only/6a484e97df4740a5/hybrid-{adaptive,layout-first}/`
and `outputs/adapted/6a484e97df4740a5/hybrid-{adaptive,layout-first}/`
(`transcription.txt`, `transcription.json` with raw/LLM/Chandra text per block, `predictions.jsonl`).

All three pages have no native text and contain full-page scans. Native PDF
inspection cannot prove the absence of figures/tables inside those scans, so the
adaptive router conservatively uses Route D. A full-page raster is distinguished
from an embedded illustration. The sample header says "4 Pages", but the actual
PDF contains **three** pages; the pipeline uses the PDF page count.

## ELLMW weights: IAM pretraining + Chandra-supervised adaptation

```bash
# 1. Public IAM handwritten words (HF: priyank-m/IAM_words_text_recognition),
#    cached under ~/.cache/ehar_iam. Same prepare_word preprocessing as inference.
.venv/bin/python pretrain_iam.py --epochs 40 --workers 24 --overwrite
#    -> checkpoints/ellmw_best.pt (+ .history.json)

# 2. Chandra layout + ELLMW word crops for the script
.venv/bin/python main.py "sample_script.pdf" --mode prepare-labels --output outputs/sample_run

# 3. Writer adaptation from Chandra pseudo-labels, with leave-one-page-out evaluation
.venv/bin/python adapt.py outputs/sample_run/6a484e97df4740a5/prepare-labels-adaptive \
  --student-id sample-writer-001
#    -> checkpoints/ellmw_adapted_sample-writer-001.pt
#    -> <run>/adaptation/{report.json, pseudo_labels.jsonl, pseudo_label_crops/}

# 4. Full pipeline with either checkpoint
.venv/bin/python main.py "sample_script.pdf" --mode hybrid --variant adaptive --output outputs/iam_only
.venv/bin/python main.py "sample_script.pdf" --mode hybrid --variant adaptive --output outputs/adapted \
  --checkpoint checkpoints/ellmw_adapted_sample-writer-001.pt
```

Adaptation reads each word crop with ELLMW and aligns the reads with Chandra's
tokens for the region. The alignment is a DP whose pair cost combines normalised
CER with a width-per-character prior. Pairs with cost ≤ `adaptation.max_pair_cost`
become pseudo-labels. ELLMW is fine-tuned on them with IAM replay, for
`adaptation.rounds` rounds. The pseudo-label manifest has `verified=false`: it is
a starting point for manual labelling, not ground truth.

**Results on the sample** (3 pages, ~400 Chandra tokens in text regions):

| Model | Evaluation | CER | WER |
|---|---|---|---|
| IAM pretrained | IAM validation words (unseen IAM writers, true labels) | 0.229 | word acc. 0.622 |
| IAM only | vs Chandra, leave-one-page-out | 0.607 | 0.993 |
| Chandra-adapted | vs Chandra, **leave-one-page-out** (honest, page unseen) | 0.523 | 0.889 |
| IAM only | full hybrid pipeline vs Chandra | 0.604 | 0.983 |
| Chandra-adapted | full hybrid pipeline vs Chandra (**in-sample**, optimistic) | 0.316 | 0.471 |

The adaptive and layout-first variants give identical numbers here, because
every page of this scan routes to D (Chandra layout). Out of 36 blocks, the LLM
corrector accepted 3 corrections. It rejected 30 for excessive word changes:
with the proposal's exact prompt, Qwen often answers conversationally ("There
are no answers provided…") or rewrites heavily, and the gate blocks this. LLM
correction changed WER by under 0.01.

Limitations:

- This is far from the paper's reported 97.8%.
- 32×128 inputs give only 32 CTC steps, so long cursive words degrade.
- Segmentation still merges words where descenders touch the next line, and it
  splits some cursive words.
- Segmentation hyperparameters were tuned by comparing segment counts with
  Chandra word counts on this same sample. This is mild leakage, of
  hyperparameters only.
- The adapted checkpoint lists the writer in `train_writers`, so `main.py` warns
  it is not an unseen-writer test.
- Chandra itself makes errors. Agreement is therefore a proxy, not accuracy.

## Preparing the scanned-PDF dataset

Scanned PDFs are inputs, not supervised HTR labels. For each additional PDF:

1. Run `prepare-labels` with its stable pseudonymous `--student-id`.
2. Inspect renders, regions and word crops. Remove printed text, signatures and
   crossed-out text; split merged words or repair bad crops.
3. Copy/merge the label templates into `labels.verified.jsonl`. Each record needs:

   ```json
   {"id":"unique-crop-id","student_id":"writer-001","split":"train","image":"/absolute/path/word.png","text":"actualword","verified":true,"handwriting_verified":true}
   ```

4. Assign **whole writers**, not pages, to `train`, `validation`, and `test`.
   At least separate train and validation writers are required to train;
   preserve additional unseen writers for final testing.
5. The single supplied script is insufficient for writer-disjoint development
   and testing. Do not copy its pages into different splits.

Chandra's actual output often labels handwriting simply `Text` or `List-Item`;
it does not reliably distinguish printed/handwritten text. Candidate regions are
therefore marked **unverified**, not silently asserted to be handwriting.
For handwriting-only full inference, copy `regions.review.template.json`, set
`include=false` on non-answer regions, adjust/split boxes to exclude crossed-out
pixels, mark included regions `handwriting_verified=true`, and set the top-level
`verified=true`. Pass it via `--regions-file`. PDF hash, DPI and bounds are
validated. Reviewed regions force the layout path; unreviewed output stays
flagged for human review.

## Training and running ELLMW

```bash
.venv/bin/python train.py labels.verified.jsonl

# After training; change student ID for each held-out writer.
.venv/bin/python main.py "sample_script.pdf" \
  --mode hybrid --variant adaptive --student-id sample-writer-001 \
  --regions-file regions.verified.json --output outputs/hybrid_test

.venv/bin/python main.py "sample_script.pdf" \
  --mode hybrid --variant layout-first --student-id sample-writer-001 \
  --regions-file regions.verified.json --output outputs/layout_test

# Explicitly exercise Route C and its automatic low-confidence fallback:
.venv/bin/python main.py another.pdf --mode ellmw --output outputs/route_c_test
```

Without a checkpoint, full recognition raises a clear error **before processing**.
The checkpoint records the training alphabet, preprocessing, writer splits and
manifest hash. Loading requires compatible architecture/preprocessing. Training
selects the best validation CER, never test performance; test labels are not used
to construct the alphabet. Unsupported validation characters and overlength CTC
targets raise errors rather than silently dropping characters.

### Explicit architectural interpretation

The paper describes 32x128 word images, channels 64, 256, 256, 512, 512, and an
ambiguous final CNN/LSTM description. This implementation uses:

```
1x32x128 -> Conv64 -> Pool2x2 -> 64x16x64
         -> Conv256 -> Pool2x2 -> 256x8x32
         -> Conv256 -> Pool2x1 -> 256x4x32
         -> Conv512+BN -> Conv512+BN -> Pool2x1 -> 512x2x32
         -> Conv512(kernel2x1) -> 512x1x32
         -> BiLSTM(hidden=256, layers=1) -> character logits -> CTC
```

"LSTM 256 layers" is interpreted as **256 hidden units**, not a 256-layer network.
CTC, bidirectionality, padding, the last CNN kernel and asymmetric pooling are
documented implementation choices required to make the prose executable. The
paper's preprocessing equations contain undefined terms and are not executable
algorithms; conventional median denoising, adaptive thresholding, near-horizontal/
vertical ruling-line removal (curved ruled lines are tracked and erased with a
polynomial fit), connected-component line assignment and word grouping
(`segment_word_images`; touching lines are cut midway between line peaks), masked
isolated-ink word crops, and bounded deskewing are used instead. Segments whose
ELLMW read is symbol-only (specks, ruling remnants, filler dashes) are dropped
(`ellmw.drop_symbol_only_segments`). These heuristics can damage strokes or merge/split cursive words;
manual crop verification is essential. Deskewing is applied inside word crops,
so output boxes remain in the original page coordinate frame.

The default is current upstream **Chandra OCR 2**, not the earlier Chandra model
size mentioned in the proposals. Model identity is configurable and recorded.
Official SDK chunks are already in the supplied image's pixel coordinates;
they are **not** incorrectly treated as normalized boxes. The SDK may internally
resize model input, but crops/overlays map back to the full 300-DPI render.

### Local LLM correction and confidence

`config.yaml` selects the local Qwen2.5-3B-Instruct corrector. Its weights were
already cached on this machine. `local_files_only=true` prevents automatic
downloads for correction; missing weights raise an error. To download that public
model on a new machine, explicitly set this option false or pre-download it.
Set `llm.enabled=false` for an explicitly recorded no-correction ablation.
Chandra is unloaded before the corrector loads to reduce peak GPU memory.

The supplied correction prompt is retained. Raw text, candidate corrections,
mean token log-likelihood and acceptance decisions are preserved. Corrections
with worse LM plausibility, excessive word edits, empty output or token-limit
truncation are rejected. **This does not prove semantic preservation**; changed
text remains flagged. Prefer raw output for verbatim archival transcription.
Generation/model errors are surfaced, not silently replaced with success output.

Greedy CTC emission probabilities are **uncalibrated proxies**, not guaranteed
word correctness. No fictional LLM confidence is generated. The 0.75 fallback
uses the available word-confidence proxy. Every uncalibrated or unverified region
stays flagged regardless of its score. Cross-engine agreement is reported
separately, not confused with ground-truth accuracy.

## Evaluation and calibration

Copy the page reference template, transcribe manually and set `verified=true`.
Reference and prediction IDs and writer IDs must match exactly. For Chandra-only
evaluation, reference all retained page text. For reviewed handwriting-only
hybrid output, reference only the same handwritten answer scope.

```bash
.venv/bin/python evaluate.py references.verified.jsonl \
  outputs/sample_run/6a484e97df4740a5/prepare-labels-adaptive/predictions.jsonl \
  --output outputs/sample_evaluation.json
```

Metrics include micro-averaged WER/CER, **unclipped** `1-WER`, the paper's
multiset BoW recall-error variant (does not penalize insertions), per-writer and
per-question-type scores, raw/reported word ECE, question-labelled IoU segmentation F1,
annotated misrouting rate and route latency. WER is authoritative.
Only whitespace is normalized; case/punctuation are retained. Empty reference
denominators and missing annotations yield **null**, not fabricated zero error.
Route latency includes inspection/Chandra/HTR and fallback time but excludes
PDF rendering and subsequent local LLM correction.

Optional reference fields:

```json
{"question_type":"long-answer","complex_layout":true,"segments":[{"question_number":"3","page":2,"bounding_box":[100,200,1800,600]}]}
```

Segmentation matching requires equal question labels/pages and IoU >= the
configured threshold. The heuristic question parser preserves unnumbered
continuations but does not reliably distinguish numbered subpoints or split
several answers inside one region. All Q/A segmentation remains review-required.
Use manually corrected segmentation annotations for publication-grade experiments.

For word calibration, evaluate manually transcribed **validation** pages with
`--split validation --word-scores validation_scores.jsonl`, then:

```bash
.venv/bin/python calibrate.py validation_scores.jsonl checkpoints/ellmw_best.pt \
  --output calibration.json
```

Set `confidence.calibration_file` accordingly. Calibration checks checkpoint
identity and writer provenance; never calibrate on the test set. ECE/calibration
scores refer to **raw pre-LLM word predictions**, and omit deletions because
there is no predicted confidence for a deleted word. Confidence bins and targets
are configuration-controlled.

The report distinguishes an observed word threshold from a provenance-checked
unseen-writer ELLMW threshold. A Chandra-only run cannot qualify as an ELLMW
result. One writer cannot establish population generalization.

## Validation and sources

```bash
.venv/bin/python -m pytest -q
```

Tests cover CTC shape/backpropagation/decoding, a synthetic train-save-load-infer
roundtrip, rejection of missing weights and writer leakage, word insertion
penalties and the exact 0.80 boundary, ECE endpoints, segmentation labels,
correction guards, 300-DPI rendering, straight/curved ruled-paper segmentation,
Chandra pseudo-label alignment and automatic
Route C fallback with preserved attempts. Synthetic tests are wiring checks,
**not evidence of handwriting accuracy**.

Sources: both local E-HAR proposal PDFs; local ELLMW paper,
DOI [10.11591/ijres.v15.i1.pp194-203](https://doi.org/10.11591/ijres.v15.i1.pp194-203);
official [Chandra repository](https://github.com/datalab-to/chandra) and its
`chandra.model.schema`, `chandra.output`, and HuggingFace SDK interfaces.
Review upstream Chandra model licensing before non-research/commercial use.
