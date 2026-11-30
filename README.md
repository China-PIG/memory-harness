# LongMemEval offline startup assets

This data-only branch supplies pinned startup assets for memory-harness when the
server cannot reach Hugging Face or raw.githubusercontent.com.

The ZIP contains the LongMemEval-S cleaned dataset (500 questions), the pinned
original answer-evaluation source, BGE-M3 tokenizer.json, and an installer that
validates every file against the hashes in the existing experiment code.
No model weights, credentials, generated predictions, or server model configuration
are included.

Sources:
- Dataset: https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/tree/98d7416c24c778c2fee6e6f3006e7a073259d48f
- Rubric: https://github.com/xiaowu0162/LongMemEval/blob/9e0b455f4ef0e2ab8f2e582289761153549043fc/src/evaluation/evaluate_qa.py
- Tokenizer: https://huggingface.co/BAAI/bge-m3/tree/5617a9f61b028005a4858fdac845db406aefb181

The original authors retain ownership; upstream licensing and use terms apply.

From the existing server repository, fetch only this branch, extract the ZIP with
`git show FETCH_HEAD:longmemeval-offline-assets.zip > longmemeval-offline-assets.zip`,
then unzip and run the installer with the experiment output directory as --root.
The existing code branch need not be switched.
