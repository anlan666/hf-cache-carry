# HF Cache Carry

Take a cached Hugging Face model to an offline machine. One Python file checks the snapshot, follows its blob links and creates a regular directory you can copy to a USB drive. The destination machine can check every byte against the included SHA-256 manifest.

**Requires Python 3.9+ with the standard library.** Download [carry.py](https://raw.githubusercontent.com/anlan666/hf-cache-carry/main/carry.py) or clone this repository. No Hugging Face login is required.

## From one computer to another

```sh
python carry.py list
# Paste one revision path printed above, inside the quotes below.
SNAPSHOT="/path/to/models--owner--model/snapshots/revision"
python carry.py inspect "$SNAPSHOT"
python carry.py pack "$SNAPSHOT" ./travel-bundle

# On the destination machine, after copying travel-bundle and carry.py:
python carry.py verify ./travel-bundle
```

Point your inference program at `travel-bundle/model/`. For a Transformers model, use that path with `from_pretrained(..., local_files_only=True)`. Inspect and verify return exit status 1 on a failed check.

## What gets checked?

| Situation | Result |
| --- | --- |
| A file lives directly in the snapshot | Copied as a regular file |
| A file points into the repo or shared blob store | Links are resolved, bytes are copied |
| A shard is declared in a weight index but missing | Inspect names the missing shard. Pack stops before publishing the bundle |
| A link is broken or points outside approved model storage | Pack reports the offending path |
| A transferred file was changed, removed or added | Verify reports the path and exits with an error |

The manifest records the repo ID, revision, relative file names, sizes and SHA-256 hashes. It describes the files present locally. An intentionally partial snapshot can pass if no cached index refers to its missing files. The tool cannot discover unlisted remote files or decide whether a model will run on your hardware. Verification checks transfer integrity against your manifest. Keep that manifest from a trusted machine.

`list` uses the standard Hub cache environment variables. Pass `--cache /path/to/hub` for a custom cache. Packing streams large weights in 1 MiB chunks. It needs disk space for the materialized files, including separate copies of duplicate names. The source cache is opened for reading.

## 中文速览

直接复制 Hugging Face 缓存里的 `snapshots` 文件夹，有时带走的只有符号链接。用 `list` 找到本地版本，`inspect` 检查断链和索引缺失的分片，`pack` 导出真实文件。拷贝后，在离线电脑执行 `verify` 校验内容，再把 `model/` 路径交给推理程序。

## Tests and reference

Run `python -m unittest -v test_carry` in the repository. The fixtures create temporary model caches with relative links, shared blobs and missing shards. The expected layout follows the [Hugging Face cache documentation](https://huggingface.co/docs/huggingface_hub/en/guides/manage-cache).

MIT licensed. Independent community project.
