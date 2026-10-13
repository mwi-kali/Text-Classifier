# Text Classifier and Summarizer

![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![Hugging Face](https://img.shields.io/badge/models-Hugging%20Face-yellow)
![FastAPI](https://img.shields.io/badge/serving-FastAPI-009688)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B)

A PDF, a text or HTML file, a web page or a YouTube link goes in. Out come the language, the sentiment from a multilingual model, the writing style, the main topics, an experimental political leaning signal, a summary and the document's outline with its title, headings, pages and tables.

The same core runs behind a Streamlit app, a FastAPI service and a command line tool, so all three give the same answer for the same document. These are the first questions worth asking of any document that arrives from the web, a scanned PDF or a transcript, often in more than one language.

## How it works

```mermaid
flowchart LR
    A[PDF / TXT / MD / HTML] --> I
    B[web page] --> R{static fetch<br/>with retries}
    R -- nearly empty --> P[headless Chromium<br/>Playwright]
    R --> I
    P --> I
    C[YouTube link] --> Y[transcript API] --> I
    I[extract text + outline<br/>headings · lists · tables · code] --> S{service.analyze}
    S --> CL[classify<br/>langdetect · multilingual sentiment<br/>zero-shot style, leaning, topics]
    S --> SU[summarise<br/>token-aware chunks with overlap<br/>abstractive or map-reduce]
    S --> UI[Streamlit] & API[FastAPI] & CLI[CLI]
```

Every interface calls one function, `service.analyze(request)`. It returns the text statistics, the source outline, the classification, the summary and the time each stage took.

## Quick start

```bash
git clone https://github.com/mwi-kali/Text-Classifier.git
cd Text-Classifier
python -m venv .venv && source .venv/bin/activate
pip install -e ".[models,ui,api,dev]" --extra-index-url https://download.pytorch.org/whl/cpu
pip install -e ".[browser]" && python -m playwright install chromium
```

```bash
streamlit run text_classifier/app.py
text-classifier analyze report.pdf
text-classifier analyze https://youtu.be/<id> --map-reduce
text-classifier analyze https://example.com/spa --render-js
text-classifier serve
pytest
```

The first request downloads the models, about 3 GB. `POST /warmup` loads them before any traffic arrives, and `docker run -v hf-cache:/models` keeps them between container restarts. The Makefile has `install`, `test`, `test-models`, `evaluate`, `ui`, `api` and `docker-run` targets.

## Interfaces

### Streamlit app

The sidebar takes a file, a URL or pasted text. Classification and summarisation can each be switched off, and the summary can be abstractive or map-reduce. Results appear as cards for sentiment with its confidence, language, style, political leaning and topics. An expander lists the detected headings with the page and table counts and says when the page had to be rendered in a browser. The summary can be downloaded as a text file.

### Command line

| Command | Options |
|---|---|
| `text-classifier analyze <file-or-url>` or `--text "…"` | `--no-classify`, `--no-summary`, `--map-reduce`, `--render-js`, `--no-tables`, `--no-lists`, `--no-code`, `--chunk-tokens`, `--overlap-tokens`, `--batch-size` |
| `text-classifier evaluate` | `--corpus eval/corpus.jsonl`, `--report-dir reports` |
| `text-classifier serve` | `--host`, `--port` |

### REST API

| Method and path | Body | Notes |
|---|---|---|
| `GET /health` | | Answers at once, even before the models load, with the configured models and how many are loaded |
| `POST /warmup` | | Loads all models |
| `POST /analyze` | `{"text": "…"}` or `{"url": "…"}` with the options below | Exactly one source, otherwise a 422 |
| `POST /analyze/file` | multipart `file`, query `summarize` and `classify` | PDF, TXT, MD and HTML |

The options of `/analyze` are `classify`, `summarize`, `summary_mode` (`abstractive` or `map-reduce`), `topics` (candidate labels of one's own), `render_js` (`null` for automatic), `include_tables`, `include_lists`, `include_code` and `max_chars` (how much text to extract).

```bash
curl -s localhost:8000/analyze -H 'content-type: application/json' \
  -d '{"url": "https://en.wikipedia.org/wiki/Nairobi", "summary_mode": "map-reduce", "topics": ["technology", "history", "transport"]}'
```

The response has this shape (the values are only an illustration).

```json
{
  "characters": 48211, "words": 7560,
  "source": {"source_type": "html", "title": "Nairobi - Wikipedia", "headings": ["History", "Geography", "..."], "tables": 6, "rendered_js": false},
  "classification": {"language": "en", "sentiment": {"label": "neutral", "score": 0.71}, "style": {"label": "formal", "score": 0.93}, "political": {"label": "centrist", "score": 0.41}, "topics": [{"label": "history", "score": 0.88}, {"label": "transport", "score": 0.64}]},
  "summary": "Nairobi is the capital and largest city of Kenya …",
  "timings_ms": {"ingest": 812.4, "classify": 1430.2, "summarize": 9120.7}
}
```

## Ingestion

| Source | Method | Handling of bad input |
|---|---|---|
| PDF | `pypdf`, page by page | Corrupt files and scans without a text layer get a clear message |
| TXT and MD | UTF-8 (with or without a BOM), UTF-16 only when a BOM says so, otherwise Windows-1252 | No garbled text from guessing the wrong encoding |
| HTML files and web pages | BeautifulSoup keeps the title, headings, paragraphs, lists, tables (rows as `a \| b \| c`), code blocks, quotes and captions and drops navigation, ads, forms, footers and duplicates | Retries with exponential back off on connection errors, 429 and 5xx, separate connect and read timeouts and a 10 MB cap |
| Pages rendered by JavaScript | Playwright with headless Chromium (the `browser` extra) | Used only when the static HTML yields almost no text, or always with `--render-js` |
| PDFs linked by URL | Detected by content type | |
| YouTube | `youtube-transcript-api` | Videos without a transcript get a plain error message |

Every source returns the same structure, the text with `title`, `headings` (one section per heading), `pages`, `tables`, `rendered_js` and `words`. `ExtractionOptions` sets which tags are kept, the shortest block worth keeping and how much text to extract.

## Classification

| Signal | Model | Notes |
|---|---|---|
| Language | `langdetect` with a fixed seed | The same answer on every run |
| Sentiment | `tabularisai/multilingual-sentiment-analysis` | Five levels from very negative to very positive in many languages |
| Style | zero shot with `facebook/bart-large-mnli` | Formal or informal |
| Political leaning | zero shot | Left leaning, centrist or right leaning, marked as experimental in the app |
| Topics | zero shot with several labels allowed | Frequent content words of the text plus a default list, or the caller's own `topics` |

Classification reads the first 350 words, where most documents say what they are about.

## Summarisation

* Text is packed sentence by sentence into chunks of up to 700 tokens, counted with the tokenizer of the BART model that writes the summary. Neighbouring chunks share 60 tokens so an idea that crosses a boundary keeps its context.
* Chunks go through the model 4 at a time and come back in document order.
* The length limits of each summary scale with its chunk, so the model is never asked for a summary longer than its input.
* Map-reduce summarises the chunks, then packs and summarises the partial summaries again until they fit in one chunk, for at most 3 rounds, rather than joining everything into one oversized input.
* Text under 40 words is returned as it is.

## Summary quality

`text-classifier evaluate` summarises each document in `eval/corpus.jsonl`, three short articles with reference summaries, in both modes and writes the table to `reports/`.

| Metric | Meaning |
|---|---|
| ROUGE-L F1 | Overlap of the longest common subsequence with the reference |
| Compression | Summary words over source words |
| Flesch reading ease | Higher reads more easily |
| Latency and peak memory | Seconds and MB per summary |
| Forward passes | How many model calls the mode needed |

With `sshleifer/distilbart-cnn-12-6` the ROUGE-L F1 is 0.24, 0.17 and 0.12 on the three documents, the same in both modes because each document fits in one chunk. CI runs the evaluation with the same summary model and a smaller zero shot model and publishes the table on the workflow summary page. ROUGE-L is written in plain Python, so the evaluation needs no extra package.

## Configuration

| Variable | Default | Notes |
|---|---|---|
| `TC_SENTIMENT_MODEL` | `tabularisai/multilingual-sentiment-analysis` | Any text classification checkpoint |
| `TC_ZERO_SHOT_MODEL` | `facebook/bart-large-mnli` | CI uses `typeform/distilbert-base-uncased-mnli` |
| `TC_SUMMARY_MODEL` | `sshleifer/distilbart-cnn-12-6` | CI tests the same model, and the quality thresholds are set for it |
| `TC_SUMMARY_CHUNK_TOKENS` | `700` | BART accepts 1,024 |
| `TC_SUMMARY_OVERLAP_TOKENS` | `60` | Context carried across chunks |
| `TC_SUMMARY_BATCH_SIZE` | `4` | Chunks per forward pass |

`text_classifier/config.py` also caps downloads at 10 MB and input at 400,000 characters and sets a 15 second HTTP timeout.

## Tests and CI

```bash
pytest
pytest -m models
pytest -m browser
```

Of the 62 tests, 59 run without downloading anything, and 3 marked `models` or `browser` use real models or a real headless browser. The `Classifier` and `Summarizer` take their pipelines as arguments, so the tests pass in fakes that record each call, which is how they check that summaries keep document order and that chunks stay within their token budget. The loader tests cover PDFs (page counts, blank scans, corrupt and mislabelled files), text encodings, HTML structure, web pages by content type, oversized downloads, network errors, malformed URLs, retries and timeouts, the browser fallback and YouTube with and without a transcript. Further tests cover empty input, unsupported files and a text of about 14,000 words through map-reduce, and the API and CLI through FastAPI's `TestClient` and the real argument parser.

GitHub Actions runs ruff and the tests on Python 3.11 and 3.12 with Chromium installed, a job with real models that writes the summary quality table, and a Docker build that checks the health endpoint.

## Deployment

```bash
make docker-run
```

The image is built in two stages, runs as a non root user and uses PyTorch for CPU only. `/health` answers before the models load, so an orchestrator does not restart the container while it starts. Models download on first use, or on `/warmup`, into the `/models` volume.

## Project layout

```
.
├── text_classifier/
│   ├── ingestion.py      files, web pages (static and headless browser), PDFs by URL, YouTube
│   ├── utils.py          Unicode safe cleaning, URL helpers, candidate topics
│   ├── models.py         lazy, cached, thread safe Hugging Face pipelines
│   ├── classification.py language, sentiment, style, leaning, topics
│   ├── summarization.py  token aware chunking with overlap, batching, map-reduce
│   ├── evaluation.py     ROUGE-L, compression, readability, latency, memory
│   ├── service.py        one analyze() for every interface
│   ├── schemas.py        pydantic request and response models
│   ├── app.py            Streamlit app
│   ├── api.py            FastAPI service
│   └── cli.py            text-classifier command
├── eval/corpus.jsonl     small evaluation corpus with reference summaries
├── reports/              summary quality table
├── tests/
├── Dockerfile
├── Makefile
├── pyproject.toml
└── .github/              CI, Dependabot, issue and pull request templates
```

## Version 2

The first version loaded every model again on each click, more than 2 GB of weights per request. Long summaries came back with their paragraphs out of order because a thread pool joined chunks in the order they finished. Chunks were measured with GPT-2's tokenizer but fed to BART, and the minimum summary length was longer than some chunks. Cleaning deleted every character outside ASCII, which broke the multilingual sentiment model, and web pages gave only titles, headings and paragraphs, with nothing at all from pages rendered by JavaScript. The loaders came from LangChain and Unstructured, spaCy was downloaded at run time, Streamlit was pinned at 1.25 and there were no tests.

Version 2 loads each model once per process behind a lock, keeps chunks in document order, counts tokens with BART's own tokenizer, cleans text without losing Unicode, keeps lists, tables, code and captions with a browser fallback, reads files with `pypdf`, `requests`, BeautifulSoup and `youtube-transcript-api`, and ships with `pyproject.toml`, tests, CI and Docker. It covers issues [#2](https://github.com/mwi-kali/Text-Classifier/issues/2) on ingestion, [#3](https://github.com/mwi-kali/Text-Classifier/issues/3) on summary quality and speed and [#4](https://github.com/mwi-kali/Text-Classifier/issues/4) on tests.

## Troubleshooting

* "No readable text found (scanned PDFs need OCR first)" means the PDF holds only images. Running `ocrmypdf` on it first adds a text layer.
* A web page that returns almost nothing is probably rendered by JavaScript. The `browser` extra or `--render-js` handles it.
* "No transcript available for that video" means the video has captions turned off.
* A slow first request means the models are still downloading or loading. A call to `/warmup` after each deploy avoids it.
* On a machine with little memory, `TC_SUMMARY_BATCH_SIZE=1` and the smaller CI models set through the `TC_*_MODEL` variables keep memory down.

## Next steps

* Summaries section by section from the extracted outline.
* Summarisation models for each language, such as mBART or mT5.
* A calibrated supervised political leaning model in place of the zero shot one, or dropping the signal.
