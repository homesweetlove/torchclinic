| model         | intervention                   | metric           |   recommended |     gain |   gain_ci |   acc_drop_pp | verdicts            |   n |
|:--------------|:-------------------------------|:-----------------|--------------:|---------:|----------:|--------------:|:--------------------|----:|
| cnn           | amp_bf16                       | latency_ms       |        1      |  0.5171  |   0.02579 |      0.01     | effective           |   3 |
| cnn           | amp_fp16                       | latency_ms       |        1      |  0.4652  |   0.02572 |     -0.003333 | effective           |   3 |
| cnn           | batch_x4                       | throughput       |        0      | -0.05188 |   0.0662  |    nan        | harmful,ineffective |   3 |
| cnn           | channels_last                  | latency_ms       |        0.6667 |  0.09733 |   0.08308 |      0        | effective           |   3 |
| copy_transfer | remove_copies_transfers        | latency_ms       |        1      |  0.5001  |   0.01841 |    nan        | effective           |   3 |
| mlp           | amp_bf16                       | latency_ms       |        1      |  0.4538  |   0.04095 |      0.003333 | effective           |   3 |
| mlp           | amp_fp16                       | latency_ms       |        1      |  0.4417  |   0.1295  |      0.003333 | effective           |   3 |
| mlp           | batch_x4                       | throughput       |        1      |  0.5834  |   0.1423  |    nan        | effective           |   3 |
| mlp           | prune_cea                      | latency_ms       |        0      | -0.09737 |   0.2016  |      0.01333  | harmful,ineffective |   3 |
| mlp           | prune_cea_without_bias_folding | latency_ms       |        0      | -0.09645 |   0.1695  |     -0.01333  | harmful,ineffective |   3 |
| mlp           | prune_lowest_activity_baseline | latency_ms       |        0      | -0.08981 |   0.1867  |      0        | harmful,ineffective |   3 |
| mlp           | prune_random_control           | latency_ms       |        0      | -0.08972 |   0.1803  |     -0.01     | harmful,ineffective |   3 |
| mlp_unstable  | gradient_clipping              | accuracy         |        1      |  0.185   |   0.06085 |    nan        | effective           |   3 |
| transformer   | activation_checkpointing       | train_peak_bytes |        1      |  0.7666  |   0       |    nan        | effective           |   3 |