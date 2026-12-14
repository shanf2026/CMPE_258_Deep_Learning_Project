### Mean score (± std. error over episodes)

| case | baseline_1m | frame_drop_0.1_1m | input_delay_1_1m | baseline_2m | baseline_3m |
|---|---|---|---|---|---|
| frame_drop 0, input_delay 0 | 7.5 ± 0.5 | 16.3 ± 1.9 | 11.5 ± 1.1 | 139.6 ± 20.6 | 223.2 ± 22.6 |
| frame_drop 0.1, input_delay 0 | 7.1 ± 0.5 | 13.8 ± 0.9 | 13.2 ± 0.9 | 96.5 ± 17.5 | 197.1 ± 21.7 |
| frame_drop 0.25, input_delay 0 | 7.4 ± 0.6 | 13.7 ± 0.9 | 13.2 ± 0.9 | 60.0 ± 12.5 | 76.9 ± 15.5 |
| frame_drop 0.5, input_delay 0 | 4.8 ± 0.4 | 11.6 ± 1.1 | 12.5 ± 0.7 | 26.8 ± 9.5 | 14.3 ± 5.8 |
| frame_drop 0, input_delay 1 | 4.9 ± 0.4 | 12.0 ± 1.1 | 19.5 ± 0.8 | 19.7 ± 7.3 | 7.1 ± 0.7 |
| frame_drop 0, input_delay 2 | 2.0 ± 0.2 | 6.0 ± 0.5 | 11.6 ± 0.8 | 6.9 ± 0.5 | 5.4 ± 0.6 |
| frame_drop 0, input_delay 4 | 1.4 ± 0.2 | 1.6 ± 0.2 | 3.9 ± 0.5 | 1.9 ± 0.3 | 4.0 ± 0.5 |

### Episodes that hit the time limit (stalled) / mean episode length

| case | baseline_1m | frame_drop_0.1_1m | input_delay_1_1m | baseline_2m | baseline_3m |
|---|---|---|---|---|---|
| frame_drop 0, input_delay 0 | 39/50 / 21461 | 6/50 / 4193 | 0/50 / 491 | 0/50 / 989 | 0/50 / 949 |
| frame_drop 0.1, input_delay 0 | 38/50 / 21037 | 7/50 / 4972 | 0/50 / 531 | 0/50 / 835 | 0/50 / 932 |
| frame_drop 0.25, input_delay 0 | 37/50 / 20766 | 10/50 / 6341 | 0/50 / 533 | 0/50 / 824 | 0/50 / 702 |
| frame_drop 0.5, input_delay 0 | 25/50 / 14464 | 10/50 / 6028 | 0/50 / 536 | 0/50 / 468 | 0/50 / 392 |
| frame_drop 0, input_delay 1 | 34/50 / 19079 | 6/50 / 4016 | 0/50 / 669 | 0/50 / 503 | 0/50 / 362 |
| frame_drop 0, input_delay 2 | 19/50 / 10598 | 4/50 / 2616 | 0/50 / 509 | 0/50 / 351 | 0/50 / 294 |
| frame_drop 0, input_delay 4 | 8/50 / 4666 | 1/50 / 892 | 0/50 / 288 | 0/50 / 217 | 0/50 / 265 |
