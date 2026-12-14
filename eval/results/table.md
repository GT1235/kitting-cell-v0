| split | policy | condition | success (95% CI) | per-part rate | parts/hour | s/part | top failure |
|---|---|---|---|---|---|---|---|
| dev | expert | nominal | 100% [93%, 100%] (n=50) | 100% | 813 | 4.4 | none |
| dev | expert | new_positions | 94% [84%, 98%] (n=50) | 98% | 650 | 5.5 | misaligned (3) |
| dev | expert | distractor | 92% [81%, 97%] (n=50) | 97% | 595 | 6.0 | misaligned (4) |
| dev | expert | lighting_camera | 94% [84%, 98%] (n=50) | 98% | 656 | 5.5 | misaligned (3) |
| dev | expert | tray_offset | 94% [84%, 98%] (n=50) | 98% | 653 | 5.5 | misaligned (3) |

| policy | sim min | parts placed | parts/hour | stalls | recoveries | failure events | mean parts between failures |
|---|---|---|---|---|---|---|---|
| expert | 30 | 350 | 700 | 3 | 7 | 27 | 13.0 |
