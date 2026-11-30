# Local data layout

Datasets are not distributed with this repository. Obtain METR-LA and PEMS-BAY from their public sources cited in the accompanying paper, then prepare the following local layout:

```text
data/<dataset>/raw/
  series.npy       # [time, node] or [time, node, feature]
  adjacency.npy    # [node, node], directed and weighted
  node_ids.npy     # [node]
  timestamps.npy   # [time], strictly increasing
```

The pipeline validates these arrays before any backbone extraction, sweep, or forecast run. Generated backbones are written below `data/<dataset>/backbones/`; neither input data nor generated artifacts are versioned.
