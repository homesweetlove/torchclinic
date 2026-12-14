| device   | model       |   seeds |   flops_unique |   params_unique |   latency_cv_across_seeds |
|:---------|:------------|--------:|---------------:|----------------:|--------------------------:|
| cpu      | cnn         |       5 |              1 |               1 |                  0.03885  |
| cpu      | mlp         |       5 |              1 |               1 |                  0.03789  |
| cpu      | resnet18    |       5 |              1 |               1 |                  0.07931  |
| cpu      | transformer |       5 |              1 |               1 |                  0.02045  |
| cuda     | cnn         |       5 |              1 |               1 |                  0.01324  |
| cuda     | mlp         |       5 |              1 |               1 |                  0.004132 |
| cuda     | resnet18    |       5 |              1 |               1 |                  0.1376   |
| cuda     | transformer |       5 |              1 |               1 |                  0.1563   |