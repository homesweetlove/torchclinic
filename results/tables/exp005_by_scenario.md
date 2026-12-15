| scenario               |   occurred |   fixed |   adaptive |   fixed_delay |   adaptive_delay |   fixed_alarm_runs |   adaptive_alarm_runs |   observe_ms |
|:-----------------------|-----------:|--------:|-----------:|--------------:|-----------------:|-------------------:|----------------------:|-------------:|
| deep_normal            |          0 |       0 |        0   |           nan |              nan |                  1 |                     0 |       2.963  |
| high_lr                |          1 |       1 |        0.9 |             0 |               14 |                  1 |                     1 |       0.9474 |
| layer_grad_scale       |          1 |       0 |        1   |           nan |                1 |                  1 |                     1 |       1.448  |
| lr_spike               |          1 |       1 |        1   |             0 |                0 |                  1 |                     1 |       0.9288 |
| nan_input              |          1 |       1 |        1   |             0 |                0 |                  1 |                     1 |       0.948  |
| normal                 |          0 |       0 |        0   |           nan |              nan |                  0 |                     0 |       0.9354 |
| stagnation_lr_drop     |          1 |       1 |        1   |             4 |               29 |                  1 |                     1 |       0.886  |
| vanishing_deep_sigmoid |          1 |       1 |        1   |             0 |                2 |                  1 |                     1 |       2.927  |