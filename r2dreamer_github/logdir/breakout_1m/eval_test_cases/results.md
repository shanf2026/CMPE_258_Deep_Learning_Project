### Mean score (± std. error over episodes)

| case | baseline_1m | input_delay_1_1m | frame_drop_0.1_1m | baseline_2m |
|---|---|---|---|---|
| frame_drop 0, input_delay 0 | 7.7 ± 0.9 | 15.4 ± 1.5 | 11.0 ± 1.6 | 77.4 ± 28.3 |
| frame_drop 0.1, input_delay 0 | 10.5 ± 1.2 | 14.5 ± 2.1 | 14.1 ± 1.5 | 198.3 ± 50.2 |
| frame_drop 0.25, input_delay 0 | 5.4 ± 0.7 | 13.5 ± 1.6 | 13.8 ± 1.8 | 100.8 ± 46.9 |
| frame_drop 0.5, input_delay 0 | 5.8 ± 1.3 | 10.5 ± 1.2 | 8.9 ± 0.9 | 11.8 ± 1.7 |
| frame_drop 0, input_delay 1 | 4.7 ± 0.5 | 21.5 ± 1.8 | 8.3 ± 1.4 | 13.3 ± 2.0 |
| frame_drop 0, input_delay 2 | 2.4 ± 0.6 | 12.6 ± 1.8 | 6.7 ± 1.2 | 6.0 ± 0.9 |
| frame_drop 0, input_delay 4 | 1.0 ± 0.3 | 5.5 ± 1.4 | 1.2 ± 0.4 | 1.9 ± 0.4 |

### Episodes that hit the time limit (stalled) / mean episode length

| case | baseline_1m | input_delay_1_1m | frame_drop_0.1_1m | baseline_2m |
|---|---|---|---|---|
| frame_drop 0, input_delay 0 | 8/10 / 21665 | 0/10 / 622 | 2/10 / 8640 | 0/10 / 798 |
| frame_drop 0.1, input_delay 0 | 7/10 / 19249 | 1/10 / 3246 | 1/10 / 3208 | 0/10 / 934 |
| frame_drop 0.25, input_delay 0 | 6/10 / 18353 | 0/10 / 582 | 1/10 / 3142 | 0/10 / 769 |
| frame_drop 0.5, input_delay 0 | 5/10 / 15442 | 0/10 / 484 | 2/10 / 5872 | 0/10 / 460 |
| frame_drop 0, input_delay 1 | 8/10 / 22822 | 0/10 / 693 | 1/10 / 3171 | 0/10 / 525 |
| frame_drop 0, input_delay 2 | 5/10 / 13604 | 0/10 / 527 | 3/10 / 8393 | 0/10 / 349 |
| frame_drop 0, input_delay 4 | 3/10 / 8532 | 0/10 / 342 | 0/10 / 174 | 0/10 / 217 |
