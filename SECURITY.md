# Security Policy

## Reporting a vulnerability

Please report security issues privately through GitHub's security advisory
feature or by opening a minimal issue that does not include exploit details.

## Data handling

- The engine is local-first: document text, chunks, embeddings, and metadata are
  stored in the SQLite database you provide.
- The default MiniLM model is downloaded from Hugging Face on first use. The
  hashing embedder and BM25 require no network access.
- No telemetry is collected by this project.
- PDF parsing relies on `pypdf`; treat untrusted PDFs as potentially unsafe
  input.

## Recommendations

- Keep index databases on encrypted or access-controlled storage when indexing
  sensitive documents.
- Do not commit `data/index.sqlite` to version control.
- Validate and sanitize any external query strings before passing them to the
  CLI or API.