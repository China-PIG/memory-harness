# Resumable LongMemEval offline assets

Same pinned archive as assets/longmemeval-offline-20261130, split into 40 chunks
of at most 2 MiB. Dataset, rubric and BGE tokenizer are unchanged. No model weights,
credentials or extra Python dependencies are included.

Use a SEPARATE blobless clone with --no-checkout. Do NOT check out the branch:
a checkout would fetch all file contents in one bulk operation again.

```bash
git clone --filter=blob:none --no-checkout --depth=1 --single-branch \
  --branch assets/longmemeval-offline-chunks-20261201 \
  git@github.com:China-PIG/memory-harness.git chunk-source
git -C chunk-source show HEAD:download.py > download-assets.py
python download-assets.py --repo chunk-source --out offline-assets
```

Each chunk is individually fetched, size/SHA-256 checked, and saved. Failed chunks
retry up to five times. If interrupted, rerun the same Python command: verified
chunks are reused. The archive is assembled only after all chunks pass. The final
archive SHA-256 is checked before installation.

Do not use ordinary full clone/fetch for this branch: it would transfer all chunks
in one long operation. Use the filtered no-checkout clone described above.

The ZIP contains the LongMemEval-S cleaned dataset (500 questions), the pinned
original answer-evaluation source, BGE-M3 tokenizer.json and an installer.
Upstream authors retain ownership; upstream licensing and use terms apply.
