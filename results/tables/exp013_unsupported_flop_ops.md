| model            | op                                |   count |
|:-----------------|:----------------------------------|--------:|
| resnet50         | aten.cudnn_batch_norm             |      53 |
| resnet50         | aten.max_pool2d_with_indices      |       1 |
| resnet50         | aten.mean                         |       1 |
| transformer_base | aten._native_multi_head_attention |      12 |
| transformer_base | aten.embedding                    |       1 |
| transformer_base | aten.mean                         |       1 |
| transformer_base | aten.native_layer_norm            |      25 |
| unet_w64         | aten.cat                          |       3 |
| unet_w64         | aten.cudnn_batch_norm             |      14 |
| unet_w64         | aten.max_pool2d_with_indices      |       3 |
| vit_b_16         | aten._native_multi_head_attention |      12 |
| vit_b_16         | aten.cat                          |       1 |
| vit_b_16         | aten.native_layer_norm            |      25 |