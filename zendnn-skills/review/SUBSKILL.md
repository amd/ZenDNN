---
name: review
description: >-
  Review a ZenDNN operator change in the working tree, or a ZenDNN pull
  request from its URL, on Linux or Windows. Hands every review to the
  orchestrator.
---

# Review

Open [orchestrator](orchestrator/SUBSKILL.md) and follow it. It opens the
common checks, the platform file, and the operator file when one exists, and
for a pull-request URL it runs the GitHub review.

## Layout

- [orchestrator](orchestrator/SUBSKILL.md): runs every review and holds the
  pull-request workflow.
- [common](common/SUBSKILL.md): checks every review runs.
- [linux](linux/SUBSKILL.md) and [windows](windows/SUBSKILL.md): platform-only
  checks.
- `<operator>.md`: one operator's own checks, named after its directory under
  `zendnnl/src/lowoha_operators/`, or after the family when operators share
  one file. Today: [group_matmul](group_matmul.md), [matmul](matmul.md),
  [reorder](reorder.md), [embedding_bag](embedding_bag.md),
  [normalization](normalization.md), [conv](conv.md), [pooling](pooling.md),
  [gdn](gdn.md), and [attention](attention.md) for `sdpa/` and
  `hstu_attention/`.
- [operator-file-guide](operator-file-guide.md): how to write or extend an
  operator file, and where each check belongs.
