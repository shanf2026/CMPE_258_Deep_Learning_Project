### Mean score (± std. error over episodes)

| case | baseline_1m | input_delay_1_1m | frame_drop_0.1_1m | baseline_2m |
|---|---|---|---|---|
| frame_drop 0, input_delay 0 | 7.5 ± 0.5 | 11.5 ± 1.1 | 16.3 ± 1.9 | 139.6 ± 20.6 |
| frame_drop 0.1, input_delay 0 | 7.1 ± 0.5 | 13.2 ± 0.9 | 13.8 ± 0.9 | 96.5 ± 17.5 |
| frame_drop 0.25, input_delay 0 | 7.4 ± 0.6 | 13.2 ± 0.9 | 13.7 ± 0.9 | 60.0 ± 12.5 |
| frame_drop 0.5, input_delay 0 | 4.8 ± 0.4 | 12.5 ± 0.7 | 11.6 ± 1.1 | 26.8 ± 9.5 |
| frame_drop 0, input_delay 1 | 4.9 ± 0.4 | 19.5 ± 0.8 | 12.0 ± 1.1 | 19.7 ± 7.3 |
| frame_drop 0, input_delay 2 | 2.0 ± 0.2 | 11.6 ± 0.8 | 6.0 ± 0.5 | 6.9 ± 0.5 |
| frame_drop 0, input_delay 4 | 1.4 ± 0.2 | 3.9 ± 0.5 | 1.6 ± 0.2 | 1.9 ± 0.3 |

### Episodes that hit the time limit (stalled) / mean episode length

| case | baseline_1m | input_delay_1_1m | frame_drop_0.1_1m | baseline_2m |
|---|---|---|---|---|
| frame_drop 0, input_delay 0 | 39/50 / 21461 | 0/50 / 491 | 6/50 / 4193 | 0/50 / 989 |
| frame_drop 0.1, input_delay 0 | 38/50 / 21037 | 0/50 / 531 | 7/50 / 4972 | 0/50 / 835 |
| frame_drop 0.25, input_delay 0 | 37/50 / 20766 | 0/50 / 533 | 10/50 / 6341 | 0/50 / 824 |
| frame_drop 0.5, input_delay 0 | 25/50 / 14464 | 0/50 / 536 | 10/50 / 6028 | 0/50 / 468 |
| frame_drop 0, input_delay 1 | 34/50 / 19079 | 0/50 / 669 | 6/50 / 4016 | 0/50 / 503 |
| frame_drop 0, input_delay 2 | 19/50 / 10598 | 0/50 / 509 | 4/50 / 2616 | 0/50 / 351 |
| frame_drop 0, input_delay 4 | 8/50 / 4666 | 0/50 / 288 | 1/50 / 892 | 0/50 / 217 |
