| split | policy | condition | success (95% CI) | per-part rate | parts/hour | s/part | top failure |
|---|---|---|---|---|---|---|---|
| dev | expert | nominal | 100% [93%, 100%] (n=50) | 100% | 795 | 4.5 | none |
| dev | expert | new_positions | 100% [93%, 100%] (n=50) | 100% | 798 | 4.5 | none |
| dev | expert | distractor | 88% [76%, 94%] (n=50) | 94% | 526 | 6.9 | timeout (6) |
| dev | expert | lighting_camera | 96% [87%, 99%] (n=50) | 97% | 677 | 5.3 | timeout (2) |
| dev | expert | tray_offset | 100% [93%, 100%] (n=50) | 100% | 792 | 4.5 | none |
| dev | coded | distractor | 100% [93%, 100%] (n=50) | 100% | 805 | 4.5 | none |
| dev | coded | lighting_camera | 100% [93%, 100%] (n=50) | 100% | 803 | 4.5 | none |
| dev | coded | new_positions | 100% [93%, 100%] (n=50) | 100% | 797 | 4.5 | none |
| dev | coded | nominal | 100% [93%, 100%] (n=50) | 100% | 803 | 4.5 | none |
| dev | coded | tray_offset | 100% [93%, 100%] (n=50) | 100% | 803 | 4.5 | none |
| hard | expert | clutter | 100% [93%, 100%] (n=50) | 100% | 805 | 4.5 | none |
| hard | expert | part_variants | 100% [93%, 100%] (n=50) | 100% | 789 | 4.6 | none |
| hard | expert | sensor_noise | 100% [93%, 100%] (n=50) | 100% | 791 | 4.5 | none |
| hard | coded | clutter | 100% [93%, 100%] (n=50) | 100% | 806 | 4.5 | none |
| hard | coded | part_variants | 96% [87%, 99%] (n=50) | 99% | 690 | 5.2 | timeout (2) |
| hard | coded | sensor_noise | 0% [0%, 7%] (n=50) | 22% | 40 | 91.0 | timeout (49) |
| heldout | expert | depth_noise | 100% [93%, 100%] (n=50) | 100% | 795 | 4.5 | none |
| heldout | expert | same_color_distractor | 90% [79%, 96%] (n=50) | 95% | 559 | 6.4 | timeout (5) |
| heldout | expert | touching_parts | 94% [84%, 98%] (n=50) | 97% | 626 | 5.7 | misaligned (2) |
| heldout | expert | lying_cylinder | 0% [0%, 7%] (n=50) | 67% | 120 | 30.0 | misaligned (46) |
| heldout | expert | size_variation | 98% [90%, 100%] (n=50) | 99% | 730 | 4.9 | timeout (1) |
| heldout | expert | color_shift | 100% [93%, 100%] (n=50) | 100% | 796 | 4.5 | none |
| heldout | expert | tray_rotated | 100% [93%, 100%] (n=50) | 100% | 792 | 4.5 | none |
| heldout | coded | color_shift | 18% [10%, 31%] (n=50) | 63% | 131 | 27.5 | timeout (38) |
| heldout | coded | depth_noise | 0% [0%, 7%] (n=50) | 0% | 0 | inf | timeout (50) |
| heldout | coded | lying_cylinder | 10% [4%, 21%] (n=50) | 70% | 135 | 26.7 | misaligned (40) |
| heldout | coded | same_color_distractor | 38% [26%, 52%] (n=50) | 81% | 204 | 17.7 | wrong_slot (25) |
| heldout | coded | size_variation | 100% [93%, 100%] (n=50) | 100% | 795 | 4.5 | none |
| heldout | coded | touching_parts | 94% [84%, 98%] (n=50) | 98% | 648 | 5.6 | misaligned (3) |
| heldout | coded | tray_rotated | 94% [84%, 98%] (n=50) | 98% | 642 | 5.6 | misaligned (3) |

| policy | sim min | parts placed | parts/hour | stalls | recoveries | failure events | mean parts between failures |
|---|---|---|---|---|---|---|---|
| expert | 30 | 348 | 696 | 4 | 0 | 4 | 87.0 |
| coded | 30 | 360 | 720 | 0 | 0 | 0 | inf |
