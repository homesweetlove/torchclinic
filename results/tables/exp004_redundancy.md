| arch   | act   | condition   |   pairs_recall |   false_redundant |
|:-------|:------|:------------|---------------:|------------------:|
| cnn    | relu  | batch_size  |         1      |            0      |
| cnn    | relu  | input_order |         1      |            0      |
| cnn    | relu  | input_shift |         1      |            0      |
| cnn    | relu  | n_samples   |         1      |            0      |
| mlp    | gelu  | batch_size  |         1      |            1.233  |
| mlp    | gelu  | input_order |         1      |            3.833  |
| mlp    | gelu  | input_shift |         1      |            1.756  |
| mlp    | gelu  | n_samples   |         1      |            1.242  |
| mlp    | relu  | batch_size  |         1      |            1.633  |
| mlp    | relu  | input_order |         1      |            3.967  |
| mlp    | relu  | input_shift |         0.9991 |            2.144  |
| mlp    | relu  | n_samples   |         1      |            1.742  |
| mlp    | tanh  | batch_size  |         1      |            0.2333 |
| mlp    | tanh  | input_order |         1      |            0      |
| mlp    | tanh  | input_shift |         1      |            0      |
| mlp    | tanh  | n_samples   |         1      |            0.2333 |