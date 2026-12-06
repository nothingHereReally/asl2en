import cv2
import numpy as np

from json import dump as writeJson, load as loadJson
from mediapipe.python.solutions.holistic import Holistic
from pathlib import Path
from shutil import copy2 as copyfile
from statistics import median
from typing import Any




PROJ_ROOT: Path   = Path(__file__).parent.parent.parent
DATASET_DIR: Path = PROJ_ROOT /"dataset" /"hybrid_ds_asl_38"
VIDEO_DIR: Path   = DATASET_DIR /"videos"
WHOLE_VID_DIR: Path         = DATASET_DIR /"whole"
WHOLE_VID_LANDMARK_DIR: Path= WHOLE_VID_DIR /"landmarks"
WHOLE_VID_SKELETON_DIR: Path= WHOLE_VID_DIR /"skeletons"
SE_LANDMARK_DIR: Path= DATASET_DIR /"landmarks"
SE_SKELETON_DIR: Path= DATASET_DIR /"skeletons"

KEY_G: str= 'gloss'

KEY_LANDMARK: str= 'landmark'
KEY_SKELETON: str= 'skeleton'
KEY_PFOLDER: str = 'parent_folder'

KEY_FILE: str= 'file'
KEY_FACE: str= 'face'
KEY_POSE: str= 'pose'
KEY_LHAND: str= 'left_hand'
KEY_RHAND: str= 'right_hand'
USE_CLAHE: bool= True
USE_MOST_RECENT: bool= True

KEY_IMGSTART: str= 'start' # counting is 1, 2, 3, ..., NOT --> 0, 1, 2, ....
KEY_IMGEND: str= 'end'     # counting is 1, 2, 3, ..., NOT --> 0, 1, 2, ....

KEY_SPLIT: str= 'split'
KEY_TRAIN: str= 'train'
KEY_VAL: str  = 'val'
KEY_TEST: str = 'test'
Q_TRAIN: int  = 8
Q_VAL: int    = 2
Q_TEST: int   = 5
IMG_SIZE: int = 158
#-- video list start ----------------------------------------------
VIDEO_LIST: list[dict]= [
    {
        KEY_G: 'book',
        KEY_TRAIN: [
            {KEY_FILE: "69241.mp4", KEY_IMGSTART:  14, KEY_IMGEND:  37,},
            {KEY_FILE: "68011.mp4", KEY_IMGSTART:   6, KEY_IMGEND:  43,},
            {KEY_FILE: "68208.mp4", KEY_IMGSTART:  22, KEY_IMGEND:  89,},
            {KEY_FILE: "70212.mp4", KEY_IMGSTART:  32, KEY_IMGEND:  65,},
            {KEY_FILE: "70266.mp4", KEY_IMGSTART:  54, KEY_IMGEND:  90,},
            {KEY_FILE: "67424.mp4", KEY_IMGSTART:  10, KEY_IMGEND:  30,},
            {KEY_FILE: "07075.mp4", KEY_IMGSTART:  24, KEY_IMGEND:  51,},
            {KEY_FILE: "07076.mp4", KEY_IMGSTART:  19, KEY_IMGEND:  67,},
        ],
        KEY_VAL: [
            {KEY_FILE: "07069.mp4", KEY_IMGSTART:  10, KEY_IMGEND:  25,},
            {KEY_FILE: "07071.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  18,},
        ],
        KEY_TEST: [
            {KEY_FILE: "65225.mp4", KEY_IMGSTART:  14, KEY_IMGEND:  43,},
            {KEY_FILE: "68012.mp4", KEY_IMGSTART:  27, KEY_IMGEND:  64,},
            {KEY_FILE: "07068.mp4", KEY_IMGSTART:  17, KEY_IMGEND:  45,},
            {KEY_FILE: "07097.mp4", KEY_IMGSTART:  19, KEY_IMGEND:  43,},
            {KEY_FILE: "07099.mp4", KEY_IMGSTART:  31, KEY_IMGEND:  52,},
        ],
    },
    {
        KEY_G: 'drink',
        KEY_TRAIN: [
            {KEY_FILE: "70173.mp4", KEY_IMGSTART:  50, KEY_IMGEND:  61,},
            {KEY_FILE: "68042.mp4", KEY_IMGSTART:  27, KEY_IMGEND:  51,},
            {KEY_FILE: "68041.mp4", KEY_IMGSTART:  22, KEY_IMGEND:  47,},
            {KEY_FILE: "17725.mp4", KEY_IMGSTART:  20, KEY_IMGEND:  45,},
            {KEY_FILE: "17726.mp4", KEY_IMGSTART:  23, KEY_IMGEND:  62,},
            {KEY_FILE: "17729.mp4", KEY_IMGSTART:  20, KEY_IMGEND:  48,},
            {KEY_FILE: "17731.mp4", KEY_IMGSTART:  21, KEY_IMGEND:  48,},
            {KEY_FILE: "17730.mp4", KEY_IMGSTART:  28, KEY_IMGEND:  55,},
            {KEY_FILE: "17732.mp4", KEY_IMGSTART:  16, KEY_IMGEND:  42,},
            {KEY_FILE: "17711.mp4", KEY_IMGSTART:  29, KEY_IMGEND:  52,},
            {KEY_FILE: "17714.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  55,},
            {KEY_FILE: "17715.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  55,},
            {KEY_FILE: "17717.mp4", KEY_IMGSTART:  23, KEY_IMGEND:  36,},
            {KEY_FILE: "17719.mp4", KEY_IMGSTART:  19, KEY_IMGEND:  34,},
            {KEY_FILE: "17709.mp4", KEY_IMGSTART:  32, KEY_IMGEND:  60,},
            {KEY_FILE: "67594.mp4", KEY_IMGSTART:  14, KEY_IMGEND:  23,},
        ],
        KEY_VAL: [
            {KEY_FILE: "17712.mp4", KEY_IMGSTART:   8, KEY_IMGEND:  32,},
            {KEY_FILE: "17734.mp4", KEY_IMGSTART:  25, KEY_IMGEND:  55,},
        ],
        KEY_TEST: [
            {KEY_FILE: "17710.mp4", KEY_IMGSTART:  17, KEY_IMGEND:  29,},
            {KEY_FILE: "69302.mp4", KEY_IMGSTART:  22, KEY_IMGEND:  57,},
            {KEY_FILE: "68538.mp4", KEY_IMGSTART:  32, KEY_IMGEND:  55,},
            {KEY_FILE: "68660.mp4", KEY_IMGSTART:   5, KEY_IMGEND:  30,},
            {KEY_FILE: "17727.mp4", KEY_IMGSTART:  24, KEY_IMGEND:  53,},
        ],
    },
    {
        KEY_G: 'computer',
        KEY_TRAIN: [
            {KEY_FILE: "12314.mp4", KEY_IMGSTART:  14, KEY_IMGEND:  38,},
            {KEY_FILE: "12318.mp4", KEY_IMGSTART:   9, KEY_IMGEND:  38,},
            {KEY_FILE: "81241.mp4", KEY_IMGSTART:  26, KEY_IMGEND:  59,},
            {KEY_FILE: "81242.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  21,},
            {KEY_FILE: "12331.mp4", KEY_IMGSTART:  24, KEY_IMGEND:  51,},
            {KEY_FILE: "12321.mp4", KEY_IMGSTART:  15, KEY_IMGEND:  55,},
            {KEY_FILE: "12322.mp4", KEY_IMGSTART:  19, KEY_IMGEND:  50,},
            {KEY_FILE: "69054.mp4", KEY_IMGSTART:  20, KEY_IMGEND: 117,},
        ],
        KEY_VAL: [
            {KEY_FILE: "12336.mp4", KEY_IMGSTART:  21, KEY_IMGEND:  53,},
            {KEY_FILE: "68028.mp4", KEY_IMGSTART:  23, KEY_IMGEND:  64,},
        ],
        KEY_TEST: [
            {KEY_FILE: "81234.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  23,},
            {KEY_FILE: "81235.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  33,},
            {KEY_FILE: "12306.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  52,},
            {KEY_FILE: "12326.mp4", KEY_IMGSTART:  13, KEY_IMGEND:  73,},
            {KEY_FILE: "12312.mp4", KEY_IMGSTART:  47, KEY_IMGEND:  81,},
        ],
    },
    {
        KEY_G: 'before',
        KEY_TRAIN: [
            {KEY_FILE: "05744.mp4", KEY_IMGSTART:  24, KEY_IMGEND:  47,},
            {KEY_FILE: "05747.mp4", KEY_IMGSTART:  22, KEY_IMGEND:  46,},
            {KEY_FILE: "81243.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  43,},
            {KEY_FILE: "81244.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  16,},
            {KEY_FILE: "81245.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  41,},
            {KEY_FILE: "05750.mp4", KEY_IMGSTART:  36, KEY_IMGEND:  58,},
            {KEY_FILE: "05748.mp4", KEY_IMGSTART:  21, KEY_IMGEND:  55,},
            {KEY_FILE: "05727.mp4", KEY_IMGSTART:  24, KEY_IMGEND:  55,},
        ],
        KEY_VAL: [
            {KEY_FILE: "05729.mp4", KEY_IMGSTART:  13, KEY_IMGEND:  36,},
            {KEY_FILE: "65167.mp4", KEY_IMGSTART:  15, KEY_IMGEND:  32,},
        ],
        KEY_TEST: [
            {KEY_FILE: "05730.mp4", KEY_IMGSTART:  10, KEY_IMGEND:  25,},
            {KEY_FILE: "05739.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  52,},
            {KEY_FILE: "05740.mp4", KEY_IMGSTART:  29, KEY_IMGEND:  49,},
            {KEY_FILE: "05733.mp4", KEY_IMGSTART:  25, KEY_IMGEND:  83,},
            {KEY_FILE: "05736.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  12,},
        ],
    },
    {
        KEY_G: 'chair',
        KEY_TRAIN: [
            {KEY_FILE: "09850.mp4", KEY_IMGSTART:   9, KEY_IMGEND:  22,},
            {KEY_FILE: "09851.mp4", KEY_IMGSTART:  35, KEY_IMGEND:  70,},
            {KEY_FILE: "65328.mp4", KEY_IMGSTART:  23, KEY_IMGEND:  50,},
            {KEY_FILE: "67483.mp4", KEY_IMGSTART:   6, KEY_IMGEND:  27,},
            {KEY_FILE: "68019.mp4", KEY_IMGSTART:  17, KEY_IMGEND:  47,},
            {KEY_FILE: "68580.mp4", KEY_IMGSTART:  13, KEY_IMGEND:  40,},
            {KEY_FILE: "70230.mp4", KEY_IMGSTART:  47, KEY_IMGEND:  93,},
            {KEY_FILE: "70263.mp4", KEY_IMGSTART:  33, KEY_IMGEND:  81,},
            {KEY_FILE: "09857.mp4", KEY_IMGSTART:  27, KEY_IMGEND:  53,},
            {KEY_FILE: "09858.mp4", KEY_IMGSTART:  34, KEY_IMGEND:  51,},
            {KEY_FILE: "09859.mp4", KEY_IMGSTART:  25, KEY_IMGEND:  35,},
            {KEY_FILE: "09860.mp4", KEY_IMGSTART:  36, KEY_IMGEND:  56,},
            {KEY_FILE: "09861.mp4", KEY_IMGSTART:  27, KEY_IMGEND:  50,},
            {KEY_FILE: "09862.mp4", KEY_IMGSTART:  21, KEY_IMGEND:  78,},
            {KEY_FILE: "09863.mp4", KEY_IMGSTART:  12, KEY_IMGEND:  64,},
            {KEY_FILE: "09865.mp4", KEY_IMGSTART:   7, KEY_IMGEND:  48,},
            {KEY_FILE: "09866.mp4", KEY_IMGSTART:  28, KEY_IMGEND:  64,},
            {KEY_FILE: "09867.mp4", KEY_IMGSTART:  23, KEY_IMGEND:  45,},
            {KEY_FILE: "09856.mp4", KEY_IMGSTART:  41, KEY_IMGEND:  45,},
        ],
        KEY_VAL: [
            {KEY_FILE: "09854.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  31,},
            {KEY_FILE: "09849.mp4", KEY_IMGSTART:  31, KEY_IMGEND:  63,},
        ],
        KEY_TEST: [
            {KEY_FILE: "09848.mp4", KEY_IMGSTART:  18, KEY_IMGEND:  60,},
            {KEY_FILE: "09855.mp4", KEY_IMGSTART:  23, KEY_IMGEND:  67,},
            {KEY_FILE: "09847.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  52,},
            {KEY_FILE: "09869.mp4", KEY_IMGSTART:  40, KEY_IMGEND:  65,},
            {KEY_FILE: "09853.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  20,},
        ],
    },
    {
        KEY_G: 'go',
        KEY_TRAIN: [
            {KEY_FILE: "24969.mp4", KEY_IMGSTART:  27, KEY_IMGEND:  60,},
            {KEY_FILE: "24970.mp4", KEY_IMGSTART:  28, KEY_IMGEND:  60,},
            {KEY_FILE: "24857.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  35,},
            {KEY_FILE: "24954.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  61,},
            {KEY_FILE: "24955.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  61,},
            {KEY_FILE: "24956.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  46,},
            {KEY_FILE: "24947.mp4", KEY_IMGSTART:  24, KEY_IMGEND:  50,},
            {KEY_FILE: "24941.mp4", KEY_IMGSTART:  16, KEY_IMGEND:  32,},
            {KEY_FILE: "24973.mp4", KEY_IMGSTART:  31, KEY_IMGEND:  55,},
            {KEY_FILE: "24943.mp4", KEY_IMGSTART:  16, KEY_IMGEND:  42,},
            {KEY_FILE: "24971.mp4", KEY_IMGSTART:  21, KEY_IMGEND:  39,},
            {KEY_FILE: "24965.mp4", KEY_IMGSTART:  17, KEY_IMGEND:  37,},
            {KEY_FILE: "68292.mp4", KEY_IMGSTART:  19, KEY_IMGEND:  38,},
        ],
        KEY_VAL: [
            {KEY_FILE: "24948.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  18,},
            {KEY_FILE: "24951.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  55,},
        ],
        KEY_TEST: [
            {KEY_FILE: "24940.mp4", KEY_IMGSTART:  18, KEY_IMGEND:  44,},
            {KEY_FILE: "24946.mp4", KEY_IMGSTART:  11, KEY_IMGEND:  27,},
            {KEY_FILE: "65824.mp4", KEY_IMGSTART:  11, KEY_IMGEND:  26,},
            {KEY_FILE: "67715.mp4", KEY_IMGSTART:  12, KEY_IMGEND:  28,},
            {KEY_FILE: "69345.mp4", KEY_IMGSTART:  15, KEY_IMGEND:  39,},
        ],
    },
    {
        KEY_G: 'clothes',
        KEY_TRAIN: [
            {KEY_FILE: "11314.mp4", KEY_IMGSTART:  22, KEY_IMGEND:  33,},
            {KEY_FILE: "11315.mp4", KEY_IMGSTART:  22, KEY_IMGEND:  53,},
            {KEY_FILE: "11316.mp4", KEY_IMGSTART:  22, KEY_IMGEND:  49,},
            {KEY_FILE: "11311.mp4", KEY_IMGSTART:  27, KEY_IMGEND:  53,},
            {KEY_FILE: "68024.mp4", KEY_IMGSTART:  12, KEY_IMGEND:  50,},
            {KEY_FILE: "68870.mp4", KEY_IMGSTART:  14, KEY_IMGEND:  35,},
            {KEY_FILE: "11327.mp4", KEY_IMGSTART:  18, KEY_IMGEND:  49,},
            {KEY_FILE: "11328.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  29,},
            {KEY_FILE: "11329.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  28,},
            {KEY_FILE: "11317.mp4", KEY_IMGSTART:   3, KEY_IMGEND:  23,},
            {KEY_FILE: "11318.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  30,},
            {KEY_FILE: "11319.mp4", KEY_IMGSTART:   2, KEY_IMGEND:  16,},
            {KEY_FILE: "11320.mp4", KEY_IMGSTART:   3, KEY_IMGEND:  25,},
            {KEY_FILE: "11322.mp4", KEY_IMGSTART:   3, KEY_IMGEND:  16,},
            {KEY_FILE: "11323.mp4", KEY_IMGSTART:  19, KEY_IMGEND:  43,},
            {KEY_FILE: "11324.mp4", KEY_IMGSTART:  29, KEY_IMGEND:  63,},
            {KEY_FILE: "11325.mp4", KEY_IMGSTART:   2, KEY_IMGEND:  23,},
            {KEY_FILE: "11326.mp4", KEY_IMGSTART:   3, KEY_IMGEND:  24,},
        ],
        KEY_VAL: [
            {KEY_FILE: "11305.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  52,},
            {KEY_FILE: "11313.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  36,},
        ],
        KEY_TEST: [
            {KEY_FILE: "11330.mp4", KEY_IMGSTART:  35, KEY_IMGEND:  49,},
            {KEY_FILE: "11312.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  55,},
            {KEY_FILE: "11310.mp4", KEY_IMGSTART:  48, KEY_IMGEND:  76,},
            {KEY_FILE: "11309.mp4", KEY_IMGSTART:  21, KEY_IMGEND:  46,},
            {KEY_FILE: "11321.mp4", KEY_IMGSTART:  25, KEY_IMGEND:  46,},
        ],
    },
    {
        KEY_G: 'who',
        KEY_TRAIN: [
            {KEY_FILE: "63239.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  46,},
            {KEY_FILE: "63227.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  18,},
            {KEY_FILE: "63231.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  56,},
            {KEY_FILE: "63241.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  34,},
            {KEY_FILE: "66778.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  24,},
            {KEY_FILE: "66779.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  19,},
            {KEY_FILE: "67066.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  15,},
            {KEY_FILE: "68183.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  23,},
            {KEY_FILE: "63219.mp4", KEY_IMGSTART:   4, KEY_IMGEND:  66,},
        ],
        KEY_VAL: [
            {KEY_FILE: "63238.mp4", KEY_IMGSTART:   2, KEY_IMGEND:  24,},
            {KEY_FILE: "69534.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  23,},
        ],
        KEY_TEST: [
            {KEY_FILE: "68890.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  34,},
            {KEY_FILE: "63233.mp4", KEY_IMGSTART:   2, KEY_IMGEND:  55,},
            {KEY_FILE: "63226.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  20,},
            {KEY_FILE: "63225.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  27,},
            {KEY_FILE: "63230.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  18,},
        ],
    },
    {
        KEY_G: 'candy',
        KEY_TRAIN: [
            {KEY_FILE: "08919.mp4", KEY_IMGSTART:  27, KEY_IMGEND:  50,},
            {KEY_FILE: "08921.mp4", KEY_IMGSTART:   6, KEY_IMGEND:  35,},
            {KEY_FILE: "08928.mp4", KEY_IMGSTART:  19, KEY_IMGEND:  34,},
            {KEY_FILE: "65299.mp4", KEY_IMGSTART:  25, KEY_IMGEND:  45,},
            {KEY_FILE: "68018.mp4", KEY_IMGSTART:  23, KEY_IMGEND:  65,},
            {KEY_FILE: "67468.mp4", KEY_IMGSTART:  13, KEY_IMGEND:  35,},
            {KEY_FILE: "68790.mp4", KEY_IMGSTART:  20, KEY_IMGEND:  51,},
            {KEY_FILE: "70326.mp4", KEY_IMGSTART:  67, KEY_IMGEND:  99,},
        ],
        KEY_VAL: [
            {KEY_FILE: "08926.mp4", KEY_IMGSTART:  26, KEY_IMGEND:  50,},
            {KEY_FILE: "08927.mp4", KEY_IMGSTART:  15, KEY_IMGEND:  46,},
        ],
        KEY_TEST: [
            {KEY_FILE: "08925.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  42,},
            {KEY_FILE: "08929.mp4", KEY_IMGSTART:  20, KEY_IMGEND:  41,},
            {KEY_FILE: "08923.mp4", KEY_IMGSTART:  11, KEY_IMGEND:  39,},
            {KEY_FILE: "08916.mp4", KEY_IMGSTART:  35, KEY_IMGEND:  62,},
            {KEY_FILE: "08915.mp4", KEY_IMGSTART:  22, KEY_IMGEND:  41,},
        ],
    },
    {
        KEY_G: 'cousin',
        KEY_TRAIN: [
            {KEY_FILE: "13640.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  59,},
            {KEY_FILE: "13641.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  43,},
            {KEY_FILE: "13642.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  40,},
            {KEY_FILE: "13631.mp4", KEY_IMGSTART:  18, KEY_IMGEND:  53,},
            {KEY_FILE: "13632.mp4", KEY_IMGSTART:  27, KEY_IMGEND:  52,},
            {KEY_FILE: "13647.mp4", KEY_IMGSTART:  22, KEY_IMGEND:  45,},
            {KEY_FILE: "13648.mp4", KEY_IMGSTART:  21, KEY_IMGEND:  40,},
            {KEY_FILE: "13646.mp4", KEY_IMGSTART:  23, KEY_IMGEND:  50,},
            {KEY_FILE: "13634.mp4", KEY_IMGSTART:  24, KEY_IMGEND:  60,},
            {KEY_FILE: "13635.mp4", KEY_IMGSTART:  35, KEY_IMGEND:  76,},
            {KEY_FILE: "13636.mp4", KEY_IMGSTART:  66, KEY_IMGEND: 105,},
            {KEY_FILE: "68592.mp4", KEY_IMGSTART:   5, KEY_IMGEND:  31,},
            {KEY_FILE: "70332.mp4", KEY_IMGSTART:  38, KEY_IMGEND:  67,},
            {KEY_FILE: "13637.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  34,},
            {KEY_FILE: "13638.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  29,},
            {KEY_FILE: "13639.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  32,},
        ],
        KEY_VAL: [
            {KEY_FILE: "13644.mp4", KEY_IMGSTART:   5, KEY_IMGEND:  32,},
            {KEY_FILE: "13645.mp4", KEY_IMGSTART:   7, KEY_IMGEND:  28,},
        ],
        KEY_TEST: [
            {KEY_FILE: "13643.mp4", KEY_IMGSTART:  28, KEY_IMGEND:  46,},
            {KEY_FILE: "13630.mp4", KEY_IMGSTART:  40, KEY_IMGEND:  76,},
            {KEY_FILE: "13633.mp4", KEY_IMGSTART:  43, KEY_IMGEND:  67,},
            {KEY_FILE: "65415.mp4", KEY_IMGSTART:  25, KEY_IMGEND:  43,},
            {KEY_FILE: "67535.mp4", KEY_IMGSTART:  20, KEY_IMGEND:  32,},
        ],
    },
    {
        KEY_G: 'mine_my',
        KEY_TRAIN: [
            {KEY_FILE: "37471.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  40,},
            {KEY_FILE: "36140.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  42,},
            {KEY_FILE: "37472.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  26,},
            {KEY_FILE: "36141.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  27,},
            {KEY_FILE: "37476.mp4", KEY_IMGSTART:  17, KEY_IMGEND:  48,},
            {KEY_FILE: "36145.mp4", KEY_IMGSTART:  18, KEY_IMGEND:  48,},
            {KEY_FILE: "37469.mp4", KEY_IMGSTART:  13, KEY_IMGEND:  52,},
            {KEY_FILE: "36139.mp4", KEY_IMGSTART:  12, KEY_IMGEND:  50,},
            {KEY_FILE: "37475.mp4", KEY_IMGSTART:  27, KEY_IMGEND:  49,},
            {KEY_FILE: "37474.mp4", KEY_IMGSTART:  10, KEY_IMGEND:  93,},
            {KEY_FILE: "67920.mp4", KEY_IMGSTART:  11, KEY_IMGEND:  23,},
            {KEY_FILE: "69404.mp4", KEY_IMGSTART:  15, KEY_IMGEND:  43,},
        ],
        KEY_VAL: [
            {KEY_FILE: "37477.mp4", KEY_IMGSTART:  31, KEY_IMGEND:  49,},
            {KEY_FILE: "36146.mp4", KEY_IMGSTART:  29, KEY_IMGEND:  49,},
        ],
        KEY_TEST: [
            {KEY_FILE: "36144.mp4", KEY_IMGSTART:  15, KEY_IMGEND:  33,},
            {KEY_FILE: "37464.mp4", KEY_IMGSTART:   4, KEY_IMGEND:  33,},
            {KEY_FILE: "37473.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  30,},
            {KEY_FILE: "36142.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  30,},
            {KEY_FILE: "37470.mp4", KEY_IMGSTART:  34, KEY_IMGEND:  54,},
        ],
    },
    {
        KEY_G: 'me',
        KEY_TRAIN: [
            {KEY_FILE: "35545.mp4",                   KEY_IMGSTART:  24, KEY_IMGEND:  41,},
            {KEY_FILE: "6366246076484883-ME.mp4",     KEY_IMGSTART:  26, KEY_IMGEND:  52,},
            {KEY_FILE: "6411588958209695-ME.mp4",     KEY_IMGSTART:  12, KEY_IMGEND:  27,},
            {KEY_FILE: "8334054758517455-ME.mp4",     KEY_IMGSTART:  54, KEY_IMGEND:  82,},
            {KEY_FILE: "5706413352425115-ME.mp4",     KEY_IMGSTART:  13, KEY_IMGEND:  23,},
            {KEY_FILE: "2576140497310784-ME.mp4",     KEY_IMGSTART:   6, KEY_IMGEND:  15,},
            {KEY_FILE: "7378759651365803-ME.mp4",     KEY_IMGSTART:  17, KEY_IMGEND:  34,},
            {KEY_FILE: "4545746926162382-ME.mp4",     KEY_IMGSTART:  52, KEY_IMGEND:  73,},
            {KEY_FILE: "7227128162421703-ME.mp4",     KEY_IMGSTART:   6, KEY_IMGEND:  25,},
            {KEY_FILE: "6421087005073287-ME.mp4",     KEY_IMGSTART:  45, KEY_IMGEND:  52,},
            {KEY_FILE: "0035172227152260316-ME.mp4",  KEY_IMGSTART:   8, KEY_IMGEND:  20,},
            {KEY_FILE: "35550.mp4",                   KEY_IMGSTART:  14, KEY_IMGEND:  42,},
            {KEY_FILE: "67879.mp4",                   KEY_IMGSTART:  10, KEY_IMGEND:  23,},
            {KEY_FILE: "22192344699736766-ME.mp4",    KEY_IMGSTART:  16, KEY_IMGEND:  22,},
            {KEY_FILE: "5691724461344478-ME.mp4",     KEY_IMGSTART:  38, KEY_IMGEND:  62,},
        ],
        KEY_VAL: [
            {KEY_FILE: "35267.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  35,},
            {KEY_FILE: "35548.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  30,},
        ],
        KEY_TEST: [
            {KEY_FILE: "35546.mp4",                   KEY_IMGSTART:   4, KEY_IMGEND:  58,},
            {KEY_FILE: "35547.mp4",                   KEY_IMGSTART:  25, KEY_IMGEND:  55,},
            {KEY_FILE: "6882259554153813-seedME.mp4", KEY_IMGSTART:  49, KEY_IMGEND:  70,},
            {KEY_FILE: "35544.mp4",                   KEY_IMGSTART:  18, KEY_IMGEND:  42,},
            {KEY_FILE: "35549.mp4",                   KEY_IMGSTART:  34, KEY_IMGEND: 107,},
        ],
    },
    {
        KEY_G: 'stomach',
        KEY_TRAIN: [
            {KEY_FILE: "54884.mp4", KEY_IMGSTART:  13, KEY_IMGEND:  40,},
            {KEY_FILE: "81247.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  32,},
            {KEY_FILE: "54881.mp4", KEY_IMGSTART:   6, KEY_IMGEND:  19,},
            {KEY_FILE: "54879.mp4", KEY_IMGSTART:   7, KEY_IMGEND:  24,},
            {KEY_FILE: "66560.mp4", KEY_IMGSTART:  15, KEY_IMGEND:  34,},
            {KEY_FILE: "67248.mp4", KEY_IMGSTART:  13, KEY_IMGEND:  30,},
            {KEY_FILE: "81246.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  28,},
            {KEY_FILE: "81248.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  56,},
        ],
        KEY_VAL: [
            {KEY_FILE: "54878.mp4", KEY_IMGSTART:   7, KEY_IMGEND:  27,},
            {KEY_FILE: "54885.mp4", KEY_IMGSTART:   9, KEY_IMGEND:  42,},
        ],
        KEY_TEST: [
            {KEY_FILE: "54870.mp4", KEY_IMGSTART:  23, KEY_IMGEND:  47,},
            {KEY_FILE: "54882.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  72,},
            {KEY_FILE: "54883.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  60,},
            {KEY_FILE: "54886.mp4", KEY_IMGSTART:  36, KEY_IMGEND:  60,},
            {KEY_FILE: "54880.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  51,},
        ],
    },
    {
        KEY_G: 'have',
        KEY_TRAIN: [
            {KEY_FILE: "26757.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  35,},
            {KEY_FILE: "26773.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  30,},
            {KEY_FILE: "26779.mp4", KEY_IMGSTART:  14, KEY_IMGEND:  29,},
            {KEY_FILE: "26770.mp4", KEY_IMGSTART:  26, KEY_IMGEND:  55,},
            {KEY_FILE: "26768.mp4", KEY_IMGSTART:   9, KEY_IMGEND:  42,},
            {KEY_FILE: "26776.mp4", KEY_IMGSTART:  12, KEY_IMGEND:  45,},
            {KEY_FILE: "26767.mp4", KEY_IMGSTART:  11, KEY_IMGEND:  39,},
            {KEY_FILE: "26766.mp4", KEY_IMGSTART:  11, KEY_IMGEND:  35,},
            {KEY_FILE: "26778.mp4", KEY_IMGSTART:  21, KEY_IMGEND:  49,},
            {KEY_FILE: "70221.mp4", KEY_IMGSTART:  27, KEY_IMGEND:  55,},
        ],
        KEY_VAL: [
            {KEY_FILE: "26775.mp4", KEY_IMGSTART:  14, KEY_IMGEND:  43,},
            {KEY_FILE: "26777.mp4", KEY_IMGSTART:  15, KEY_IMGEND:  42,},
        ],
        KEY_TEST: [
            {KEY_FILE: "68069.mp4", KEY_IMGSTART:  31, KEY_IMGEND:  64,},
            {KEY_FILE: "67746.mp4", KEY_IMGSTART:  10, KEY_IMGEND:  25,},
            {KEY_FILE: "69088.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  32,},
            {KEY_FILE: "68984.mp4", KEY_IMGSTART:  13, KEY_IMGEND:  40,},
            {KEY_FILE: "69360.mp4", KEY_IMGSTART:  24, KEY_IMGEND:  42,},
        ],
    },
    {
        KEY_G: 'need',
        KEY_TRAIN: [
            {KEY_FILE: "37887.mp4", KEY_IMGSTART:  17, KEY_IMGEND:  56,},
            {KEY_FILE: "37888.mp4", KEY_IMGSTART:  17, KEY_IMGEND:  60,},
            {KEY_FILE: "37889.mp4", KEY_IMGSTART:  17, KEY_IMGEND:  36,},
            {KEY_FILE: "67925.mp4", KEY_IMGSTART:  13, KEY_IMGEND:  39,},
            {KEY_FILE: "37891.mp4", KEY_IMGSTART:  24, KEY_IMGEND:  50,},
            {KEY_FILE: "37879.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  35,},
            {KEY_FILE: "37886.mp4", KEY_IMGSTART:  13, KEY_IMGEND:  25,},
            {KEY_FILE: "37894.mp4", KEY_IMGSTART:  10, KEY_IMGEND:  27,},
            {KEY_FILE: "37892.mp4", KEY_IMGSTART:  17, KEY_IMGEND:  46,},
            {KEY_FILE: "37893.mp4", KEY_IMGSTART:  14, KEY_IMGEND:  47,},
        ],
        KEY_VAL: [
            {KEY_FILE: "37884.mp4", KEY_IMGSTART:  24, KEY_IMGEND:  74,},
            {KEY_FILE: "37885.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  55,},
        ],
        KEY_TEST: [
            {KEY_FILE: "37881.mp4", KEY_IMGSTART:  28, KEY_IMGEND:  57,},
            {KEY_FILE: "37883.mp4", KEY_IMGSTART:  18, KEY_IMGEND:  41,},
            {KEY_FILE: "37882.mp4", KEY_IMGSTART:  22, KEY_IMGEND:  52,},
            {KEY_FILE: "68544.mp4", KEY_IMGSTART:   4, KEY_IMGEND:  36,},
            {KEY_FILE: "70237.mp4", KEY_IMGSTART:  46, KEY_IMGEND:  76,},
        ],
    },
    {
        KEY_G: 'see',
        KEY_TRAIN: [
            {KEY_FILE: "50107.mp4",                KEY_IMGSTART:  17, KEY_IMGEND:  53,},
            {KEY_FILE: "50125.mp4",                KEY_IMGSTART:   1, KEY_IMGEND:  30,},
            {KEY_FILE: "50122.mp4",                KEY_IMGSTART:   9, KEY_IMGEND:  50,},
            {KEY_FILE: "50127.mp4",                KEY_IMGSTART:  13, KEY_IMGEND:  34,},
            {KEY_FILE: "69460.mp4",                KEY_IMGSTART:  18, KEY_IMGEND:  33,},
            {KEY_FILE: "4342737241901915-SEE.mp4", KEY_IMGSTART:  33, KEY_IMGEND:  60,},
            {KEY_FILE: "6126331658791906-SEE.mp4", KEY_IMGSTART:  13, KEY_IMGEND:  31,},
            {KEY_FILE: "682277049268821-SEE.mp4",  KEY_IMGSTART:  17, KEY_IMGEND:  34,},
            {KEY_FILE: "9386805628062223-SEE.mp4", KEY_IMGSTART:  19, KEY_IMGEND:  33,},
        ],
        KEY_VAL: [
            {KEY_FILE: "68444.mp4",                KEY_IMGSTART:  23, KEY_IMGEND:  50,},
            {KEY_FILE: "2739015087815422-SEE.mp4", KEY_IMGSTART:  10, KEY_IMGEND:  29,},
        ],
        KEY_TEST: [
            {KEY_FILE: "50128.mp4", KEY_IMGSTART:  20, KEY_IMGEND:  33,},
            {KEY_FILE: "50123.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  55,},
            {KEY_FILE: "50120.mp4", KEY_IMGSTART:   6, KEY_IMGEND:  18,},
            {KEY_FILE: "50126.mp4", KEY_IMGSTART:  34, KEY_IMGEND:  50,},
            {KEY_FILE: "67178.mp4", KEY_IMGSTART:  10, KEY_IMGEND:  25,},
        ],
    },
    {
        KEY_G: 'feel',
        KEY_TRAIN: [
            {KEY_FILE: "21438.mp4", KEY_IMGSTART:  21, KEY_IMGEND:  33,},
            {KEY_FILE: "21439.mp4", KEY_IMGSTART:  23, KEY_IMGEND:  50,},
            {KEY_FILE: "21440.mp4", KEY_IMGSTART:  22, KEY_IMGEND:  40,},
            {KEY_FILE: "21425.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  49,},
            {KEY_FILE: "21434.mp4", KEY_IMGSTART:  18, KEY_IMGEND:  59,},
            {KEY_FILE: "21442.mp4", KEY_IMGSTART:  21, KEY_IMGEND:  41,},
            {KEY_FILE: "21441.mp4", KEY_IMGSTART:  13, KEY_IMGEND:  48,},
            {KEY_FILE: "65696.mp4", KEY_IMGSTART:  13, KEY_IMGEND:  33,},
        ],
        KEY_VAL: [
            {KEY_FILE: "21432.mp4", KEY_IMGSTART:  26, KEY_IMGEND:  32,},
            {KEY_FILE: "21436.mp4", KEY_IMGSTART:  14, KEY_IMGEND:  22,},
        ],
        KEY_TEST: [
            {KEY_FILE: "21435.mp4", KEY_IMGSTART:  21, KEY_IMGEND:  36,},
            {KEY_FILE: "21433.mp4", KEY_IMGSTART:  14, KEY_IMGEND:  20,},
            {KEY_FILE: "21437.mp4", KEY_IMGSTART:  21, KEY_IMGEND:  33,},
            {KEY_FILE: "67653.mp4", KEY_IMGSTART:  12, KEY_IMGEND:  20,},
            {KEY_FILE: "69319.mp4", KEY_IMGSTART:  30, KEY_IMGEND:  39,},
        ],
    },
    {
        KEY_G: 'hurt',
        KEY_TRAIN: [
            {KEY_FILE: "28453.mp4",                   KEY_IMGSTART:  16, KEY_IMGEND:  37,},
            {KEY_FILE: "28440.mp4",                   KEY_IMGSTART:  28, KEY_IMGEND:  55,},
            {KEY_FILE: "28441.mp4",                   KEY_IMGSTART:  16, KEY_IMGEND:  42,},
            {KEY_FILE: "28450.mp4",                   KEY_IMGSTART:  29, KEY_IMGEND:  58,},
            {KEY_FILE: "70147.mp4",                   KEY_IMGSTART:  52, KEY_IMGEND:  72,},
            {KEY_FILE: "16631130373956604-HURT.mp4",  KEY_IMGSTART:  33, KEY_IMGEND:  68,},
            {KEY_FILE: "9086920406108443-HURT.mp4",   KEY_IMGSTART:  13, KEY_IMGEND:  27,},
            {KEY_FILE: "2609737790861999-HURT.mp4",   KEY_IMGSTART:  18, KEY_IMGEND:  35,},
            {KEY_FILE: "39916997099175644-HURT.mp4",  KEY_IMGSTART:  10, KEY_IMGEND:  20,},
            {KEY_FILE: "5570536346951789-HURT.mp4",   KEY_IMGSTART:  14, KEY_IMGEND:  37,},
            {KEY_FILE: "012220954143284501-HURT.mp4", KEY_IMGSTART:  29, KEY_IMGEND:  57,},
        ],
        KEY_VAL: [
            {KEY_FILE: "28443.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  53,},
            {KEY_FILE: "28444.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  53,},
        ],
        KEY_TEST: [
            {KEY_FILE: "28452.mp4", KEY_IMGSTART:  26, KEY_IMGEND:  47,},
            {KEY_FILE: "28438.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  33,},
            {KEY_FILE: "28445.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  55,},
            {KEY_FILE: "28446.mp4", KEY_IMGSTART:  21, KEY_IMGEND:  56,},
            {KEY_FILE: "28454.mp4", KEY_IMGSTART:  25, KEY_IMGEND:  45,},
        ],
    },
    {
        KEY_G: 'fever',
        KEY_TRAIN: [
            {KEY_FILE: "78221.mp4", KEY_IMGSTART:   2, KEY_IMGEND:  19,},
            {KEY_FILE: "78222.mp4", KEY_IMGSTART:   4, KEY_IMGEND:  14,},
            {KEY_FILE: "78223.mp4", KEY_IMGSTART:   5, KEY_IMGEND:  89,},
            {KEY_FILE: "78224.mp4", KEY_IMGSTART:  23, KEY_IMGEND: 116,},
            {KEY_FILE: "78225.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  50,},
            {KEY_FILE: "81253.mp4", KEY_IMGSTART:   5, KEY_IMGEND:  33,},
            {KEY_FILE: "81254.mp4", KEY_IMGSTART:  11, KEY_IMGEND:  42,},
            {KEY_FILE: "81255.mp4", KEY_IMGSTART:  20, KEY_IMGEND:  41,},
        ],
        KEY_VAL: [
            {KEY_FILE: "78219.mp4", KEY_IMGSTART:  10, KEY_IMGEND:  43,},
            {KEY_FILE: "78220.mp4", KEY_IMGSTART:   8, KEY_IMGEND:  27,},
        ],
        KEY_TEST: [
            {KEY_FILE: "78226.mp4", KEY_IMGSTART:  24, KEY_IMGEND:  50,},
            {KEY_FILE: "81249.mp4", KEY_IMGSTART:  44, KEY_IMGEND:  65,},
            {KEY_FILE: "81252.mp4", KEY_IMGSTART:  46, KEY_IMGEND:  69,},
            {KEY_FILE: "81250.mp4", KEY_IMGSTART:  23, KEY_IMGEND:  57,},
            {KEY_FILE: "81251.mp4", KEY_IMGSTART:  17, KEY_IMGEND:  52,},
        ],
    },
    {
        KEY_G: 'dizzy',
        KEY_TRAIN: [
            {KEY_FILE: "16980.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  91,},
            {KEY_FILE: "16988.mp4", KEY_IMGSTART:  17, KEY_IMGEND:  53,},
            {KEY_FILE: "16982.mp4", KEY_IMGSTART:  17, KEY_IMGEND:  49,},
            {KEY_FILE: "78228.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  60,},
            {KEY_FILE: "78229.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  56,},
            {KEY_FILE: "81257.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  34,},
            {KEY_FILE: "81258.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  24,},
            {KEY_FILE: "81259.mp4", KEY_IMGSTART:  19, KEY_IMGEND:  38,},
            {KEY_FILE: "81260.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  39,},
        ],
        KEY_VAL: [
            {KEY_FILE: "16986.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  57,},
            {KEY_FILE: "16985.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  28,},
        ],
        KEY_TEST: [
            {KEY_FILE: "16987.mp4", KEY_IMGSTART:  23, KEY_IMGEND:  58,},
            {KEY_FILE: "16984.mp4", KEY_IMGSTART:  21, KEY_IMGEND:  68,},
            {KEY_FILE: "65501.mp4", KEY_IMGSTART:  30, KEY_IMGEND:  50,},
            {KEY_FILE: "78227.mp4", KEY_IMGSTART:  22, KEY_IMGEND:  49,},
            {KEY_FILE: "81256.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  23,},
        ],
    },
    {
        KEY_G: 'headache',
        KEY_TRAIN: [
            {KEY_FILE: "26841.mp4", KEY_IMGSTART:  20, KEY_IMGEND:  38,},
            {KEY_FILE: "26842.mp4", KEY_IMGSTART:  28, KEY_IMGEND:  42,},
            {KEY_FILE: "26843.mp4", KEY_IMGSTART:  28, KEY_IMGEND:  52,},
            {KEY_FILE: "26844.mp4", KEY_IMGSTART:  34, KEY_IMGEND:  74,},
            {KEY_FILE: "26846.mp4", KEY_IMGSTART:  29, KEY_IMGEND:  61,},
            {KEY_FILE: "26838.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  41,},
            {KEY_FILE: "26834.mp4", KEY_IMGSTART:  27, KEY_IMGEND:  46,},
            {KEY_FILE: "26845.mp4", KEY_IMGSTART:  21, KEY_IMGEND:  40,},
            {KEY_FILE: "26835.mp4", KEY_IMGSTART:  31, KEY_IMGEND:  61,},
            {KEY_FILE: "26836.mp4", KEY_IMGSTART:  22, KEY_IMGEND:  52,},
        ],
        KEY_VAL: [
            {KEY_FILE: "65881.mp4", KEY_IMGSTART:  14, KEY_IMGEND:  32,},
            {KEY_FILE: "67747.mp4", KEY_IMGSTART:  14, KEY_IMGEND:  28,},
        ],
        KEY_TEST: [
            {KEY_FILE: "26832.mp4", KEY_IMGSTART:  14, KEY_IMGEND:  38,},
            {KEY_FILE: "26839.mp4", KEY_IMGSTART:   4, KEY_IMGEND:  46,},
            {KEY_FILE: "26840.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  45,},
            {KEY_FILE: "26837.mp4", KEY_IMGSTART:  13, KEY_IMGEND:  53,},
            {KEY_FILE: "26833.mp4", KEY_IMGSTART:  25, KEY_IMGEND:  44,},
        ],
    },
    {
        KEY_G: 'doctor',
        KEY_TRAIN: [
            {KEY_FILE: "17022.mp4", KEY_IMGSTART:  28, KEY_IMGEND:  63,},
            {KEY_FILE: "17023.mp4", KEY_IMGSTART:  22, KEY_IMGEND:  48,},
            {KEY_FILE: "67579.mp4", KEY_IMGSTART:   9, KEY_IMGEND:  29,},
            {KEY_FILE: "68842.mp4", KEY_IMGSTART:  28, KEY_IMGEND:  68,},
            {KEY_FILE: "70049.mp4", KEY_IMGSTART:  26, KEY_IMGEND:  54,},
            {KEY_FILE: "17017.mp4", KEY_IMGSTART:  24, KEY_IMGEND:  58,},
            {KEY_FILE: "17016.mp4", KEY_IMGSTART:  19, KEY_IMGEND:  53,},
            {KEY_FILE: "65504.mp4", KEY_IMGSTART:  18, KEY_IMGEND:  40,},
            {KEY_FILE: "17025.mp4", KEY_IMGSTART:  17, KEY_IMGEND:  42,},
            {KEY_FILE: "65503.mp4", KEY_IMGSTART:  16, KEY_IMGEND:  41,},
            {KEY_FILE: "17024.mp4", KEY_IMGSTART:  17, KEY_IMGEND:  47,},
            {KEY_FILE: "17018.mp4", KEY_IMGSTART:  14, KEY_IMGEND:  45,},
        ],
        KEY_VAL: [
            {KEY_FILE: "17014.mp4", KEY_IMGSTART:  29, KEY_IMGEND:  53,},
            {KEY_FILE: "17015.mp4", KEY_IMGSTART:  48, KEY_IMGEND:  72,},
        ],
        KEY_TEST: [
            {KEY_FILE: "17007.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  43,},
            {KEY_FILE: "17020.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  55,},
            {KEY_FILE: "17019.mp4", KEY_IMGSTART:   1, KEY_IMGEND:  48,},
            {KEY_FILE: "17013.mp4", KEY_IMGSTART:  13, KEY_IMGEND:  50,},
            {KEY_FILE: "17026.mp4", KEY_IMGSTART:  31, KEY_IMGEND:  61,},
        ],
    },
    {
        KEY_G: 'body',
        KEY_TRAIN: [
            {KEY_FILE: "23152470677862436-BODY.mp4",    KEY_IMGSTART:  13, KEY_IMGEND:  32,},
            {KEY_FILE: "14988750046183918-BODY.mp4",    KEY_IMGSTART:  20, KEY_IMGEND:  29,},
            {KEY_FILE: "22658344717761292-BODY.mp4",    KEY_IMGSTART:  23, KEY_IMGEND:  43,},
            {KEY_FILE: "5487980874423544-BODY.mp4",     KEY_IMGSTART:  24, KEY_IMGEND:  41,},
            {KEY_FILE: "6459896690781501-BODY.mp4",     KEY_IMGSTART:  20, KEY_IMGEND:  41,},
            {KEY_FILE: "3219216092683568-BODY.mp4",     KEY_IMGSTART:  28, KEY_IMGEND:  34,},
            {KEY_FILE: "7381642274284421-BODY.mp4",     KEY_IMGSTART:  18, KEY_IMGEND:  31,},
            {KEY_FILE: "3003852815347694-seedBODY.mp4", KEY_IMGSTART:  18, KEY_IMGEND:  28,},
        ],
        KEY_VAL: [
            {KEY_FILE: "38673461744862414-BODY.mp4", KEY_IMGSTART:  23, KEY_IMGEND:  40,},
            {KEY_FILE: "31812874442193184-BODY.mp4", KEY_IMGSTART:  39, KEY_IMGEND:  57,},
        ],
        KEY_TEST: [
            {KEY_FILE: "18110186267814066-BODY.mp4",  KEY_IMGSTART:  27, KEY_IMGEND:  46,},
            {KEY_FILE: "7111482896558119-BODY.mp4",   KEY_IMGSTART:  11, KEY_IMGEND:  25,},
            {KEY_FILE: "012509162398409268-BODY.mp4", KEY_IMGSTART:  22, KEY_IMGEND:  31,},
            {KEY_FILE: "023036288555289275-BODY.mp4", KEY_IMGSTART:  32, KEY_IMGEND:  37,},
            {KEY_FILE: "18235319744310297-BODY.mp4",  KEY_IMGSTART:  10, KEY_IMGEND:  22,},
        ],
    },
    {
        KEY_G: 'ear',
        KEY_TRAIN: [
            {KEY_FILE: "6904017055031177-EAR.mp4",     KEY_IMGSTART:  16, KEY_IMGEND:  33,},
            {KEY_FILE: "06251353179823571-EAR.mp4",    KEY_IMGSTART:  12, KEY_IMGEND:  23,},
            {KEY_FILE: "3550234595479076-EAR.mp4",     KEY_IMGSTART:  19, KEY_IMGEND:  50,},
            {KEY_FILE: "23747369865179402-EAR.mp4",    KEY_IMGSTART:  31, KEY_IMGEND:  89,},
            {KEY_FILE: "004887131733942285-EAR.mp4",   KEY_IMGSTART:  18, KEY_IMGEND:  58,},
            {KEY_FILE: "015143605161060059-EAR.mp4",   KEY_IMGSTART:  12, KEY_IMGEND:  27,},
            {KEY_FILE: "393295857925948-EAR.mp4",      KEY_IMGSTART:  27, KEY_IMGEND:  47,},
            {KEY_FILE: "3597923622170567-EAR.mp4",     KEY_IMGSTART:  30, KEY_IMGEND:  59,},
            {KEY_FILE: "4496497579994534-EAR.mp4",     KEY_IMGSTART:  15, KEY_IMGEND:  31,},
            {KEY_FILE: "156747591554246-EAR.mp4",      KEY_IMGSTART:  18, KEY_IMGEND:  30,},
            {KEY_FILE: "24470512221089535-EAR.mp4",    KEY_IMGSTART:  13, KEY_IMGEND:  31,},
            {KEY_FILE: "1856278575298309-seedEAR.mp4", KEY_IMGSTART:  13, KEY_IMGEND:  43,},
            {KEY_FILE: "1677354883522144-EAR.mp4",     KEY_IMGSTART:  22, KEY_IMGEND:  50,},
        ],
        KEY_VAL: [
            {KEY_FILE: "4402580501014326-EAR.mp4",  KEY_IMGSTART:  24, KEY_IMGEND:  51,},
            {KEY_FILE: "48472331371206123-EAR.mp4", KEY_IMGSTART:  15, KEY_IMGEND:  31,},
        ],
        KEY_TEST: [
            {KEY_FILE: "7453873486095204-EAR.mp4",  KEY_IMGSTART:  13, KEY_IMGEND:  33,},
            {KEY_FILE: "22124278737999714-EAR.mp4", KEY_IMGSTART:  24, KEY_IMGEND:  48,},
            {KEY_FILE: "4886596064274962-EAR.mp4",  KEY_IMGSTART:  11, KEY_IMGEND:  42,},
            {KEY_FILE: "4980479911230302-EAR.mp4",  KEY_IMGSTART:  22, KEY_IMGEND:  44,},
            {KEY_FILE: "468644667228318-EAR.mp4",   KEY_IMGSTART:  11, KEY_IMGEND:  19,},
        ],
    },
    {
        KEY_G: 'eyes',
        KEY_TRAIN: [
            {KEY_FILE: "4799020574000763-EYES.mp4",     KEY_IMGSTART:  34, KEY_IMGEND:  56,},
            {KEY_FILE: "1417646504520429-EYES.mp4",     KEY_IMGSTART:  12, KEY_IMGEND:  35,},
            {KEY_FILE: "06163237568266666-EYES.mp4",    KEY_IMGSTART:  15, KEY_IMGEND:  34,},
            {KEY_FILE: "0259965808147955-EYES.mp4",     KEY_IMGSTART:  15, KEY_IMGEND:  31,},
            {KEY_FILE: "32332228660933526-EYES.mp4",    KEY_IMGSTART:  14, KEY_IMGEND:  27,},
            {KEY_FILE: "32695601160288645-EYES.mp4",    KEY_IMGSTART:  22, KEY_IMGEND:  45,},
            {KEY_FILE: "0825936687116755-EYES.mp4",     KEY_IMGSTART:  37, KEY_IMGEND:  52,},
            {KEY_FILE: "015907943367508448-EYES.mp4",   KEY_IMGSTART:  23, KEY_IMGEND:  38,},
            {KEY_FILE: "32913239320491705-EYES.mp4",    KEY_IMGSTART:  15, KEY_IMGEND:  32,},
            {KEY_FILE: "11765090581788384-EYES.mp4",    KEY_IMGSTART:  14, KEY_IMGEND:  36,},
            {KEY_FILE: "024859836566530236-EYES.mp4",   KEY_IMGSTART:  17, KEY_IMGEND:  35,},
            {KEY_FILE: "2960811103126946-EYES.mp4",     KEY_IMGSTART:  18, KEY_IMGEND:  37,},
            {KEY_FILE: "1710485018536383-seedEYES.mp4", KEY_IMGSTART:  20, KEY_IMGEND:  44,},
        ],
        KEY_VAL: [
            {KEY_FILE: "4798839631383074-EYES.mp4",  KEY_IMGSTART:  10, KEY_IMGEND:  27,},
            {KEY_FILE: "18542508287605441-EYES.mp4", KEY_IMGSTART:  13, KEY_IMGEND:  24,},
        ],
        KEY_TEST: [
            {KEY_FILE: "09936405951023719-EYES.mp4", KEY_IMGSTART:  12, KEY_IMGEND:  24,},
            {KEY_FILE: "23137361727286043-EYES.mp4", KEY_IMGSTART:  23, KEY_IMGEND:  46,},
            {KEY_FILE: "3703962814561417-EYES.mp4",  KEY_IMGSTART:  17, KEY_IMGEND:  41,},
            {KEY_FILE: "31593048576495075-EYES.mp4", KEY_IMGSTART:  11, KEY_IMGEND:  33,},
            {KEY_FILE: "4324249049090094-EYES.mp4",  KEY_IMGSTART:  13, KEY_IMGEND:  34,},
        ],
    },
    {
        KEY_G: 'head',
        KEY_TRAIN: [
            {KEY_FILE: "04384724186611-HEAD.mp4",    KEY_IMGSTART:  14, KEY_IMGEND:  38,},
            {KEY_FILE: "209949774531083-HEAD.mp4",   KEY_IMGSTART:  22, KEY_IMGEND:  43,},
            {KEY_FILE: "14486467848103057-HEAD.mp4", KEY_IMGSTART:  22, KEY_IMGEND:  34,},
            {KEY_FILE: "3011506857442785-HEAD.mp4",  KEY_IMGSTART:  18, KEY_IMGEND:  44,},
            {KEY_FILE: "7216744097791985-HEAD.mp4",  KEY_IMGSTART:  36, KEY_IMGEND:  57,},
            {KEY_FILE: "6723633822967117-HEAD.mp4",  KEY_IMGSTART:  24, KEY_IMGEND:  44,},
            {KEY_FILE: "24680684027267863-HEAD.mp4", KEY_IMGSTART:  41, KEY_IMGEND:  61,},
            {KEY_FILE: "49019167048619505-HEAD.mp4", KEY_IMGSTART:  20, KEY_IMGEND:  33,},
            {KEY_FILE: "09712564478415864-HEAD.mp4", KEY_IMGSTART:  27, KEY_IMGEND:  51,},
            {KEY_FILE: "2820341113576026-HEAD.mp4",  KEY_IMGSTART:  18, KEY_IMGEND:  40,},
            {KEY_FILE: "24673566947760395-HEAD.mp4", KEY_IMGSTART:  23, KEY_IMGEND:  35,},
            {KEY_FILE: "1434058469566546-HEAD.mp4",  KEY_IMGSTART:  25, KEY_IMGEND:  43,},
        ],
        KEY_VAL: [
            {KEY_FILE: "6435251723193283-HEAD.mp4", KEY_IMGSTART:  18, KEY_IMGEND:  30,},
            {KEY_FILE: "6931138867364373-HEAD.mp4", KEY_IMGSTART:  17, KEY_IMGEND:  31,},
        ],
        KEY_TEST: [
            {KEY_FILE: "22456983792819685-HEAD.mp4", KEY_IMGSTART:  14, KEY_IMGEND:  24,},
            {KEY_FILE: "5670994066372224-HEAD.mp4",  KEY_IMGSTART:  22, KEY_IMGEND:  34,},
            {KEY_FILE: "42134820560428166-HEAD.mp4", KEY_IMGSTART:  17, KEY_IMGEND:  30,},
            {KEY_FILE: "708769017680714-HEAD.mp4",   KEY_IMGSTART:  12, KEY_IMGEND:  22,},
            {KEY_FILE: "18306126220160568-HEAD.mp4", KEY_IMGSTART:  16, KEY_IMGEND:  30,},
        ],
    },
    {
        KEY_G: 'nose',
        KEY_TRAIN: [
            {KEY_FILE: "08859205707077078-NOSE.mp4",    KEY_IMGSTART:  12, KEY_IMGEND:  18,},
            {KEY_FILE: "6032656220146979-NOSE.mp4",     KEY_IMGSTART:  12, KEY_IMGEND:  36,},
            {KEY_FILE: "11213721786275399-NOSE.mp4",    KEY_IMGSTART:  11, KEY_IMGEND:  23,},
            {KEY_FILE: "2691787200603868-NOSE.mp4",     KEY_IMGSTART:  16, KEY_IMGEND:  22,},
            {KEY_FILE: "37138484525407467-NOSE.mp4",    KEY_IMGSTART:  13, KEY_IMGEND:  34,},
            {KEY_FILE: "12789189992227112-NOSE.mp4",    KEY_IMGSTART:  16, KEY_IMGEND:  63,},
            {KEY_FILE: "09217547618470956-NOSE.mp4",    KEY_IMGSTART:  16, KEY_IMGEND:  45,},
            {KEY_FILE: "33334259968320534-NOSE.mp4",    KEY_IMGSTART:  14, KEY_IMGEND:  23,},
            {KEY_FILE: "27103930782829466-NOSE.mp4",    KEY_IMGSTART:  31, KEY_IMGEND:  48,},
            {KEY_FILE: "024011464372713398-NOSE.mp4",   KEY_IMGSTART:  16, KEY_IMGEND:  40,},
            {KEY_FILE: "6657895793756088-NOSE.mp4",     KEY_IMGSTART:  23, KEY_IMGEND:  49,},
            {KEY_FILE: "6746586649060085-NOSE.mp4",     KEY_IMGSTART:  18, KEY_IMGEND:  28,},
            {KEY_FILE: "3712619010031373-seedNOSE.mp4", KEY_IMGSTART:  13, KEY_IMGEND:  30,},
        ],
        KEY_VAL: [
            {KEY_FILE: "27763818780548877-NOSE.mp4", KEY_IMGSTART:  15, KEY_IMGEND:  34,},
            {KEY_FILE: "2649632981009986-NOSE.mp4",  KEY_IMGSTART:  15, KEY_IMGEND:  23,},
        ],
        KEY_TEST: [
            {KEY_FILE: "6652814499755777-NOSE.mp4",  KEY_IMGSTART:  13, KEY_IMGEND:  29,},
            {KEY_FILE: "388468441362549-NOSE.mp4",   KEY_IMGSTART:   6, KEY_IMGEND:  19,},
            {KEY_FILE: "388068410054895-NOSE.mp4",   KEY_IMGSTART:  17, KEY_IMGEND:  45,},
            {KEY_FILE: "05530025137611427-NOSE.mp4", KEY_IMGSTART:  17, KEY_IMGEND:  23,},
            {KEY_FILE: "11100447586620077-NOSE.mp4", KEY_IMGSTART:  33, KEY_IMGEND:  52,},
        ],
    },
    {
        KEY_G: 'chin',
        KEY_TRAIN: [
            {KEY_FILE: "45798047890015803-CHIN 2.mp4",  KEY_IMGSTART:  13, KEY_IMGEND:  24,},
            {KEY_FILE: "11642380273775732-CHIN 2.mp4",  KEY_IMGSTART:  25, KEY_IMGEND:  33,},
            {KEY_FILE: "5804474557706663-CHIN 2.mp4",   KEY_IMGSTART:  13, KEY_IMGEND:  51,},
            {KEY_FILE: "45079112918929276-CHIN 2.mp4",  KEY_IMGSTART:  23, KEY_IMGEND:  49,},
            {KEY_FILE: "7489397758558725-CHIN 2.mp4",   KEY_IMGSTART:  18, KEY_IMGEND:  34,},
            {KEY_FILE: "6126017782493465-CHIN 2.mp4",   KEY_IMGSTART:  15, KEY_IMGEND:  20,},
            {KEY_FILE: "25405637892250943-CHIN 2.mp4",  KEY_IMGSTART:  17, KEY_IMGEND:  43,},
            {KEY_FILE: "3969659858373005-CHIN 2.mp4",   KEY_IMGSTART:  18, KEY_IMGEND:  37,},
            {KEY_FILE: "17378200161913648-CHIN 2.mp4",  KEY_IMGSTART:  12, KEY_IMGEND:  20,},
            {KEY_FILE: "30852673069728254-CHIN 2.mp4",  KEY_IMGSTART:  30, KEY_IMGEND:  52,},
            {KEY_FILE: "028431370391587052-CHIN 2.mp4", KEY_IMGSTART:  17, KEY_IMGEND:  31,},
            {KEY_FILE: "41965703854599123-CHIN 2.mp4",  KEY_IMGSTART:  12, KEY_IMGEND:  24,},
        ],
        KEY_VAL: [
            {KEY_FILE: "1921109044689493-CHIN 2.mp4", KEY_IMGSTART:  23, KEY_IMGEND:  53,},
            {KEY_FILE: "3145184748224372-CHIN 2.mp4", KEY_IMGSTART:  19, KEY_IMGEND:  44,},
        ],
        KEY_TEST: [
            {KEY_FILE: "09176723865512693-CHIN 2.mp4",    KEY_IMGSTART:  18, KEY_IMGEND:  39,},
            {KEY_FILE: "22956006243428684-CHIN 2.mp4",    KEY_IMGSTART:  24, KEY_IMGEND:  52,},
            {KEY_FILE: "6388058030166044-CHIN 2.mp4",     KEY_IMGSTART:  10, KEY_IMGEND:  27,},
            {KEY_FILE: "09101309522440815-CHIN 2.mp4",    KEY_IMGSTART:  16, KEY_IMGEND:  31,},
            {KEY_FILE: "7475699875205186-seedCHIN 2.mp4", KEY_IMGSTART:  20, KEY_IMGEND:  37,},
        ],
    },
    {
        KEY_G: 'gum',
        KEY_TRAIN: [
            {KEY_FILE: "07050828584534741-GUM.mp4", KEY_IMGSTART:  16, KEY_IMGEND:  47,},
            {KEY_FILE: "6525706206661304-GUM.mp4",  KEY_IMGSTART:  20, KEY_IMGEND:  47,},
            {KEY_FILE: "15670060196174318-GUM.mp4", KEY_IMGSTART:  12, KEY_IMGEND:  18,},
            {KEY_FILE: "7959535258775348-GUM.mp4",  KEY_IMGSTART:  22, KEY_IMGEND:  62,},
            {KEY_FILE: "6083769831208186-GUM.mp4",  KEY_IMGSTART:  14, KEY_IMGEND:  34,},
            {KEY_FILE: "41310640938491505-GUM.mp4", KEY_IMGSTART:   9, KEY_IMGEND:  22,},
            {KEY_FILE: "49233665334372345-GUM.mp4", KEY_IMGSTART:  27, KEY_IMGEND:  56,},
            {KEY_FILE: "6833405506171966-GUM.mp4",  KEY_IMGSTART:  16, KEY_IMGEND:  69,},
            {KEY_FILE: "07804494694411823-GUM.mp4", KEY_IMGSTART:  18, KEY_IMGEND:  62,},
            {KEY_FILE: "6458203226414239-GUM.mp4",  KEY_IMGSTART:  16, KEY_IMGEND:  37,},
            {KEY_FILE: "7567845252066006-GUM.mp4",  KEY_IMGSTART:  12, KEY_IMGEND:  29,},
            {KEY_FILE: "17151697988510128-GUM.mp4", KEY_IMGSTART:  32, KEY_IMGEND:  48,},
            {KEY_FILE: "7553281453781038-GUM.mp4",  KEY_IMGSTART:  21, KEY_IMGEND:  62,},
        ],
        KEY_VAL: [
            {KEY_FILE: "0663439230334546-GUM.mp4", KEY_IMGSTART:  17, KEY_IMGEND:  39,},
            {KEY_FILE: "7307539259823796-GUM.mp4", KEY_IMGSTART:  15, KEY_IMGEND:  35,},
        ],
        KEY_TEST: [
            {KEY_FILE: "018213254785876654-GUM.mp4", KEY_IMGSTART:   9, KEY_IMGEND:  32,},
            {KEY_FILE: "3704551309457076-GUM.mp4",   KEY_IMGSTART:  14, KEY_IMGEND:  27,},
            {KEY_FILE: "8098218886424609-GUM.mp4",   KEY_IMGSTART:  14, KEY_IMGEND:  43,},
            {KEY_FILE: "5169364593751733-GUM.mp4",   KEY_IMGSTART:  13, KEY_IMGEND:  42,},
            {KEY_FILE: "6774779032894782-GUM.mp4",   KEY_IMGSTART:  19, KEY_IMGEND:  41,},
        ],
    },
    {
        KEY_G: 'mouth',
        KEY_TRAIN: [
            {KEY_FILE: "5193451899614112-MOUTH.mp4",  KEY_IMGSTART:  11, KEY_IMGEND:  43,},
            {KEY_FILE: "17189033119247688-MOUTH.mp4", KEY_IMGSTART:  16, KEY_IMGEND:  41,},
            {KEY_FILE: "11034432898849245-MOUTH.mp4", KEY_IMGSTART:  32, KEY_IMGEND:  48,},
            {KEY_FILE: "36938644349320904-MOUTH.mp4", KEY_IMGSTART:  27, KEY_IMGEND:  51,},
            {KEY_FILE: "07770960749445921-MOUTH.mp4", KEY_IMGSTART:  13, KEY_IMGEND:  37,},
            {KEY_FILE: "27934471953770945-MOUTH.mp4", KEY_IMGSTART:  20, KEY_IMGEND:  45,},
            {KEY_FILE: "03816967766642465-MOUTH.mp4", KEY_IMGSTART:  17, KEY_IMGEND:  33,},
            {KEY_FILE: "38571484397842015-MOUTH.mp4", KEY_IMGSTART:   9, KEY_IMGEND:  27,},
            {KEY_FILE: "08629381582280149-MOUTH.mp4", KEY_IMGSTART:  16, KEY_IMGEND:  40,},
            {KEY_FILE: "36090957279237323-MOUTH.mp4", KEY_IMGSTART:  12, KEY_IMGEND:  39,},
            {KEY_FILE: "38196977602640914-MOUTH.mp4", KEY_IMGSTART:  22, KEY_IMGEND:  40,},
        ],
        KEY_VAL: [
            {KEY_FILE: "3755885673667929-MOUTH.mp4",  KEY_IMGSTART:  22, KEY_IMGEND:  68,},
            {KEY_FILE: "16288519431904458-MOUTH.mp4", KEY_IMGSTART:  24, KEY_IMGEND:  59,},
        ],
        KEY_TEST: [
            {KEY_FILE: "3108143937298642-MOUTH.mp4",  KEY_IMGSTART:  18, KEY_IMGEND:  37,},
            {KEY_FILE: "43438530362822236-MOUTH.mp4", KEY_IMGSTART:  29, KEY_IMGEND:  53,},
            {KEY_FILE: "5432467311144609-MOUTH.mp4",  KEY_IMGSTART:  20, KEY_IMGEND:  38,},
            {KEY_FILE: "5022024196847912-MOUTH.mp4",  KEY_IMGSTART:  17, KEY_IMGEND:  31,},
            {KEY_FILE: "5548976355283721-MOUTH.mp4",  KEY_IMGSTART:  26, KEY_IMGEND:  52,},
        ],
    },
    {
        KEY_G: 'neck',
        KEY_TRAIN: [
            {KEY_FILE: "40869836172089014-NECK.mp4", KEY_IMGSTART:  27, KEY_IMGEND:  55,},
            {KEY_FILE: "392847143355763-NECK.mp4",   KEY_IMGSTART:  12, KEY_IMGEND:  37,},
            {KEY_FILE: "04541132470344267-NECK.mp4", KEY_IMGSTART:  25, KEY_IMGEND:  66,},
            {KEY_FILE: "7132418799120459-NECK.mp4",  KEY_IMGSTART:  12, KEY_IMGEND:  35,},
            {KEY_FILE: "2914346788925697-NECK.mp4",  KEY_IMGSTART:  15, KEY_IMGEND:  39,},
            {KEY_FILE: "2117672377435793-NECK.mp4",  KEY_IMGSTART:  13, KEY_IMGEND:  41,},
            {KEY_FILE: "1105210028899144-NECK.mp4",  KEY_IMGSTART:  17, KEY_IMGEND:  45,},
            {KEY_FILE: "10197900855285669-NECK.mp4", KEY_IMGSTART:  19, KEY_IMGEND:  51,},
            {KEY_FILE: "11253959737739772-NECK.mp4", KEY_IMGSTART:  13, KEY_IMGEND:  30,},
        ],
        KEY_VAL: [
            {KEY_FILE: "5912486425716992-NECK.mp4", KEY_IMGSTART:  32, KEY_IMGEND:  56,},
            {KEY_FILE: "6444945863834219-NECK.mp4", KEY_IMGSTART:  21, KEY_IMGEND:  53,},
        ],
        KEY_TEST: [
            {KEY_FILE: "7432560177781751-NECK.mp4",   KEY_IMGSTART:  32, KEY_IMGEND:  54,},
            {KEY_FILE: "010111338865819608-NECK.mp4", KEY_IMGSTART:  10, KEY_IMGEND:  38,},
            {KEY_FILE: "029915112474971917-NECK.mp4", KEY_IMGSTART:  14, KEY_IMGEND:  29,},
            {KEY_FILE: "002159742772197104-NECK.mp4", KEY_IMGSTART:  18, KEY_IMGEND:  32,},
            {KEY_FILE: "46050718150682335-NECK.mp4",  KEY_IMGSTART:  17, KEY_IMGEND:  36,},
        ],
    },
    {
        KEY_G: 'tongue',
        KEY_TRAIN: [
            {KEY_FILE: "16538366877078858-TONGUE.mp4",    KEY_IMGSTART:  11, KEY_IMGEND:  31,},
            {KEY_FILE: "2928599376925225-TONGUE.mp4",     KEY_IMGSTART:  18, KEY_IMGEND:  36,},
            {KEY_FILE: "4578141062450063-TONGUE.mp4",     KEY_IMGSTART:  23, KEY_IMGEND:  40,},
            {KEY_FILE: "1731074372958592-TONGUE.mp4",     KEY_IMGSTART:  17, KEY_IMGEND:  35,},
            {KEY_FILE: "5322853783203081-TONGUE.mp4",     KEY_IMGSTART:  11, KEY_IMGEND:  33,},
            {KEY_FILE: "3766203415307263-TONGUE.mp4",     KEY_IMGSTART:  17, KEY_IMGEND:  34,},
            {KEY_FILE: "44185907261489477-TONGUE.mp4",    KEY_IMGSTART:  10, KEY_IMGEND:  23,},
            {KEY_FILE: "29312176513514654-TONGUE.mp4",    KEY_IMGSTART:  21, KEY_IMGEND:  35,},
            {KEY_FILE: "43750843655956917-TONGUE.mp4",    KEY_IMGSTART:  16, KEY_IMGEND:  35,},
            {KEY_FILE: "18793572427530347-TONGUE.mp4",    KEY_IMGSTART:   8, KEY_IMGEND:  27,},
            {KEY_FILE: "4716794408227516-TONGUE.mp4",     KEY_IMGSTART:  15, KEY_IMGEND:  33,},
            {KEY_FILE: "5231084233910046-seedTONGUE.mp4", KEY_IMGSTART:  14, KEY_IMGEND:  29,},
        ],
        KEY_VAL: [
            {KEY_FILE: "7378948905149243-TONGUE.mp4", KEY_IMGSTART:   9, KEY_IMGEND:  24,},
            {KEY_FILE: "5125705967911591-TONGUE.mp4", KEY_IMGSTART:   9, KEY_IMGEND:  28,},
        ],
        KEY_TEST: [
            {KEY_FILE: "25040182027203084-TONGUE.mp4", KEY_IMGSTART:  11, KEY_IMGEND:  24,},
            {KEY_FILE: "2995978175034413-TONGUE.mp4",  KEY_IMGSTART:  12, KEY_IMGEND:  25,},
            {KEY_FILE: "11388872998746447-TONGUE.mp4", KEY_IMGSTART:  18, KEY_IMGEND:  44,},
            {KEY_FILE: "10952554539506631-TONGUE.mp4", KEY_IMGSTART:  16, KEY_IMGEND:  22,},
            {KEY_FILE: "3180818311436544-TONGUE.mp4",  KEY_IMGSTART:  21, KEY_IMGEND:  45,},
        ],
    },
    {
        KEY_G: 'arm',
        KEY_TRAIN: [
            {KEY_FILE: "3280914345213024-ARM 3.mp4",  KEY_IMGSTART:  18, KEY_IMGEND:  26,},
            {KEY_FILE: "1703736894296095-ARM 3.mp4",  KEY_IMGSTART:  25, KEY_IMGEND:  42,},
            {KEY_FILE: "1766551266387144-ARM 3.mp4",  KEY_IMGSTART:  24, KEY_IMGEND:  33,},
            {KEY_FILE: "1535086938572987-ARM 3.mp4",  KEY_IMGSTART:  22, KEY_IMGEND:  29,},
            {KEY_FILE: "252084110246515-ARM 3.mp4",   KEY_IMGSTART:  25, KEY_IMGEND:  45,},
            {KEY_FILE: "46904377801196495-ARM 3.mp4", KEY_IMGSTART:  18, KEY_IMGEND:  28,},
            {KEY_FILE: "18436257304546988-ARM 3.mp4", KEY_IMGSTART:  20, KEY_IMGEND:  32,},
            {KEY_FILE: "06875405886440444-ARM 3.mp4", KEY_IMGSTART:  21, KEY_IMGEND:  32,},
            {KEY_FILE: "40026841881315-ARM 3.mp4",    KEY_IMGSTART:  20, KEY_IMGEND:  27,},
            {KEY_FILE: "18252662803841702-ARM 3.mp4", KEY_IMGSTART:  25, KEY_IMGEND:  34,},
            {KEY_FILE: "3532171049708259-ARM 3.mp4",  KEY_IMGSTART:  13, KEY_IMGEND:  25,},
            {KEY_FILE: "6451133306899228-ARM 3.mp4",  KEY_IMGSTART:  13, KEY_IMGEND:  30,},
            {KEY_FILE: "44775996014584885-ARM 3.mp4", KEY_IMGSTART:  20, KEY_IMGEND:  46,},
        ],
        KEY_VAL: [
            {KEY_FILE: "46398054082560547-ARM 3.mp4", KEY_IMGSTART:  27, KEY_IMGEND:  38,},
            {KEY_FILE: "13014078898215797-ARM 3.mp4", KEY_IMGSTART:  33, KEY_IMGEND:  43,},
        ],
        KEY_TEST: [
            {KEY_FILE: "6252908560318753-ARM 3.mp4",     KEY_IMGSTART:  16, KEY_IMGEND:  27,},
            {KEY_FILE: "20151143656361903-ARM 3.mp4",    KEY_IMGSTART:  33, KEY_IMGEND:  52,},
            {KEY_FILE: "38957968308015767-ARM 3.mp4",    KEY_IMGSTART:  48, KEY_IMGEND:  63,},
            {KEY_FILE: "3875903439603874-ARM 3.mp4",     KEY_IMGSTART:  26, KEY_IMGEND:  40,},
            {KEY_FILE: "5617325649329079-seedARM 3.mp4", KEY_IMGSTART:  20, KEY_IMGEND:  32,},
        ],
    },
    {
        KEY_G: 'finger',
        KEY_TRAIN: [
            {KEY_FILE: "33057973168830923-FINGER.mp4",  KEY_IMGSTART:  12, KEY_IMGEND:  29,},
            {KEY_FILE: "2196507384016626-FINGER.mp4",   KEY_IMGSTART:   7, KEY_IMGEND:  13,},
            {KEY_FILE: "47727751077906433-FINGER.mp4",  KEY_IMGSTART:  15, KEY_IMGEND:  29,},
            {KEY_FILE: "30123812533804895-FINGER.mp4",  KEY_IMGSTART:  12, KEY_IMGEND:  32,},
            {KEY_FILE: "19511824774736541-FINGER.mp4",  KEY_IMGSTART:  11, KEY_IMGEND:  27,},
            {KEY_FILE: "006007887322393879-FINGER.mp4", KEY_IMGSTART:  29, KEY_IMGEND:  58,},
            {KEY_FILE: "3237225336922218-FINGER.mp4",   KEY_IMGSTART:  17, KEY_IMGEND:  42,},
            {KEY_FILE: "3017633228385066-FINGER.mp4",   KEY_IMGSTART:  12, KEY_IMGEND:  24,},
            {KEY_FILE: "6325675928394079-FINGER.mp4",   KEY_IMGSTART:  29, KEY_IMGEND:  42,},
            {KEY_FILE: "6537381381903058-FINGER.mp4",   KEY_IMGSTART:  19, KEY_IMGEND:  31,},
        ],
        KEY_VAL: [
            {KEY_FILE: "3781013762752725-FINGER.mp4", KEY_IMGSTART:  37, KEY_IMGEND:  63,},
            {KEY_FILE: "3825663392118379-FINGER.mp4", KEY_IMGSTART:  31, KEY_IMGEND:  49,},
        ],
        KEY_TEST: [
            {KEY_FILE: "4033702656472984-FINGER.mp4",      KEY_IMGSTART:  12, KEY_IMGEND:  16,},
            {KEY_FILE: "42851478328968695-FINGER.mp4",     KEY_IMGSTART:  15, KEY_IMGEND:  30,},
            {KEY_FILE: "35791960976845894-FINGER.mp4",     KEY_IMGSTART:  23, KEY_IMGEND:  45,},
            {KEY_FILE: "06889282709145239-FINGER.mp4",     KEY_IMGSTART:  16, KEY_IMGEND:  39,},
            {KEY_FILE: "31835717268957353-seedFINGER.mp4", KEY_IMGSTART:  17, KEY_IMGEND:  37,},
        ],
    },
    {
        KEY_G: 'hands',
        KEY_TRAIN: [
            {KEY_FILE: "09820261529418906-HANDS.mp4", KEY_IMGSTART:  10, KEY_IMGEND:  20,},
            {KEY_FILE: "6719352826133227-HANDS.mp4",  KEY_IMGSTART:  14, KEY_IMGEND:  34,},
            {KEY_FILE: "6368495873121254-HANDS.mp4",  KEY_IMGSTART:   8, KEY_IMGEND:  26,},
            {KEY_FILE: "24253465795861295-HANDS.mp4", KEY_IMGSTART:  16, KEY_IMGEND:  52,},
            {KEY_FILE: "04268194927860791-HANDS.mp4", KEY_IMGSTART:  22, KEY_IMGEND:  38,},
            {KEY_FILE: "8187487299677705-HANDS.mp4",  KEY_IMGSTART:  28, KEY_IMGEND:  58,},
            {KEY_FILE: "7720364098262635-HANDS.mp4",  KEY_IMGSTART:  17, KEY_IMGEND:  37,},
            {KEY_FILE: "41033415539817586-HANDS.mp4", KEY_IMGSTART:  19, KEY_IMGEND:  40,},
        ],
        KEY_VAL: [
            {KEY_FILE: "31487135960578416-HANDS.mp4", KEY_IMGSTART:  18, KEY_IMGEND:  28,},
            {KEY_FILE: "3802234939313722-HANDS.mp4",  KEY_IMGSTART:  13, KEY_IMGEND:  26,},
        ],
        KEY_TEST: [
            {KEY_FILE: "4141697998179248-HANDS.mp4",  KEY_IMGSTART:  22, KEY_IMGEND:  37,},
            {KEY_FILE: "5315418020402818-HANDS.mp4",  KEY_IMGSTART:  14, KEY_IMGEND:  33,},
            {KEY_FILE: "5548063463829158-HANDS.mp4",  KEY_IMGSTART:  11, KEY_IMGEND:  27,},
            {KEY_FILE: "13923543055899334-HANDS.mp4", KEY_IMGSTART:  15, KEY_IMGEND:  31,},
            {KEY_FILE: "6720783140394533-HANDS.mp4",  KEY_IMGSTART:  22, KEY_IMGEND:  45,},
        ],
    },
    {
        KEY_G: 'heart',
        KEY_TRAIN: [
            {KEY_FILE: "6466497454416145-HEARTBODY.mp4",  KEY_IMGSTART:  22, KEY_IMGEND:  40,},
            {KEY_FILE: "5710813665222216-HEARTBODY.mp4",  KEY_IMGSTART:  24, KEY_IMGEND:  53,},
            {KEY_FILE: "561963088245941-HEARTBODY.mp4",   KEY_IMGSTART:  14, KEY_IMGEND:  34,},
            {KEY_FILE: "5977460365096976-HEARTBODY.mp4",  KEY_IMGSTART:  28, KEY_IMGEND:  41,},
            {KEY_FILE: "2898262557497693-HEARTBODY.mp4",  KEY_IMGSTART:  18, KEY_IMGEND:  44,},
            {KEY_FILE: "4070974316820264-HEARTBODY.mp4",  KEY_IMGSTART:  14, KEY_IMGEND:  32,},
            {KEY_FILE: "6597977577129788-HEARTBODY.mp4",  KEY_IMGSTART:  13, KEY_IMGEND:  37,},
            {KEY_FILE: "14629201741355402-HEARTBODY.mp4", KEY_IMGSTART:  10, KEY_IMGEND:  34,},
            {KEY_FILE: "20132491671886066-HEARTBODY.mp4", KEY_IMGSTART:  29, KEY_IMGEND:  64,},
            {KEY_FILE: "5754764115128781-HEARTBODY.mp4",  KEY_IMGSTART:  21, KEY_IMGEND:  45,},
            {KEY_FILE: "23476630068245297-HEARTBODY.mp4", KEY_IMGSTART:  20, KEY_IMGEND:  39,},
            {KEY_FILE: "5145420536026162-HEARTBODY.mp4",  KEY_IMGSTART:   9, KEY_IMGEND:  29,},
            {KEY_FILE: "47938919974598626-HEARTBODY.mp4", KEY_IMGSTART:  17, KEY_IMGEND:  42,},
        ],
        KEY_VAL: [
            {KEY_FILE: "21189655894981962-HEARTBODY.mp4", KEY_IMGSTART:  10, KEY_IMGEND:  38,},
            {KEY_FILE: "5885245957009604-HEARTBODY.mp4",  KEY_IMGSTART:  14, KEY_IMGEND:  48,},
        ],
        KEY_TEST: [
            {KEY_FILE: "5396509619343579-HEARTBODY.mp4",  KEY_IMGSTART:  23, KEY_IMGEND:  62,},
            {KEY_FILE: "32138134663150675-HEARTBODY.mp4", KEY_IMGSTART:  22, KEY_IMGEND:  50,},
            {KEY_FILE: "06823095187885575-HEARTBODY.mp4", KEY_IMGSTART:  32, KEY_IMGEND:  61,},
            {KEY_FILE: "20146972673867425-HEARTBODY.mp4", KEY_IMGSTART:  16, KEY_IMGEND:  31,},
            {KEY_FILE: "0596738632892615-HEARTBODY.mp4",  KEY_IMGSTART:  23, KEY_IMGEND:  43,},
        ],
    },
    {
        KEY_G: 'lungs',
        KEY_TRAIN: [
            {KEY_FILE: "5830051383767008-LUNGS.mp4",  KEY_IMGSTART:  13, KEY_IMGEND:  36,},
            {KEY_FILE: "982114265618838-LUNGS.mp4",   KEY_IMGSTART:  18, KEY_IMGEND:  36,},
            {KEY_FILE: "07014496526883707-LUNGS.mp4", KEY_IMGSTART:  12, KEY_IMGEND:  27,},
            {KEY_FILE: "25611976222926836-LUNGS.mp4", KEY_IMGSTART:  24, KEY_IMGEND:  49,},
            {KEY_FILE: "2960784973349957-LUNGS.mp4",  KEY_IMGSTART:  19, KEY_IMGEND:  39,},
            {KEY_FILE: "5915817261595504-LUNGS.mp4",  KEY_IMGSTART:  14, KEY_IMGEND:  40,},
            {KEY_FILE: "5064445532351614-LUNGS.mp4",  KEY_IMGSTART:  13, KEY_IMGEND:  32,},
            {KEY_FILE: "5351840003920145-LUNGS.mp4",  KEY_IMGSTART:  20, KEY_IMGEND:  29,},
        ],
        KEY_VAL: [
            {KEY_FILE: "5647565128465428-LUNGS.mp4",  KEY_IMGSTART:  22, KEY_IMGEND:  52,},
            {KEY_FILE: "17927180292408784-LUNGS.mp4", KEY_IMGSTART:  13, KEY_IMGEND:  35,},
        ],
        KEY_TEST: [
            {KEY_FILE: "5897532389009943-LUNGS.mp4",  KEY_IMGSTART:  16, KEY_IMGEND:  38,},
            {KEY_FILE: "3156394499603383-LUNGS.mp4",  KEY_IMGSTART:  16, KEY_IMGEND:  62,},
            {KEY_FILE: "5847004858651264-LUNGS.mp4",  KEY_IMGSTART:  17, KEY_IMGEND:  32,},
            {KEY_FILE: "03926378975519795-LUNGS.mp4", KEY_IMGSTART:  15, KEY_IMGEND:  36,},
            {KEY_FILE: "1361388675596844-LUNGS.mp4",  KEY_IMGSTART:  20, KEY_IMGEND:  40,},
        ],
    },
    {
        KEY_G: 'shoulder',
        KEY_TRAIN: [
            {KEY_FILE: "5030770445869783-SHOULDER.mp4",    KEY_IMGSTART:  13, KEY_IMGEND:  23,},
            {KEY_FILE: "0015823648451052108-SHOULDER.mp4", KEY_IMGSTART:  24, KEY_IMGEND:  47,},
            {KEY_FILE: "5375547392845288-SHOULDER.mp4",    KEY_IMGSTART:  16, KEY_IMGEND:  31,},
            {KEY_FILE: "620816222847451-SHOULDER.mp4",     KEY_IMGSTART:  19, KEY_IMGEND:  32,},
            {KEY_FILE: "33812397275866224-SHOULDER.mp4",   KEY_IMGSTART:  21, KEY_IMGEND:  45,},
            {KEY_FILE: "6101256568316258-SHOULDER.mp4",    KEY_IMGSTART:  25, KEY_IMGEND:  35,},
            {KEY_FILE: "6045076691946099-SHOULDER.mp4",    KEY_IMGSTART:  36, KEY_IMGEND:  51,},
            {KEY_FILE: "286056050097667-SHOULDER.mp4",     KEY_IMGSTART:  13, KEY_IMGEND:  69,},
            {KEY_FILE: "1674492320377452-SHOULDER.mp4",    KEY_IMGSTART:  47, KEY_IMGEND:  54,},
            {KEY_FILE: "10026272000810366-SHOULDER.mp4",   KEY_IMGSTART:  23, KEY_IMGEND:  32,},
        ],
        KEY_VAL: [
            {KEY_FILE: "33477858047544085-SHOULDER.mp4", KEY_IMGSTART:  28, KEY_IMGEND:  39,},
            {KEY_FILE: "564853635851184-SHOULDER.mp4",   KEY_IMGSTART:  38, KEY_IMGEND:  60,},
        ],
        KEY_TEST: [
            {KEY_FILE: "08082334261631097-SHOULDER.mp4", KEY_IMGSTART:  29, KEY_IMGEND:  57,},
            {KEY_FILE: "0752008538127451-SHOULDER.mp4",  KEY_IMGSTART:  18, KEY_IMGEND:  41,},
            {KEY_FILE: "5688080856457567-SHOULDER.mp4",  KEY_IMGSTART:  11, KEY_IMGEND:  26,},
            {KEY_FILE: "5366284286897927-SHOULDER.mp4",  KEY_IMGSTART:  19, KEY_IMGEND:  47,},
            {KEY_FILE: "372842197823239-SHOULDER.mp4",   KEY_IMGSTART:  33, KEY_IMGEND:  58,},
        ],
    }
]
#-- video list end ------------------------------------------------
FACE_CONNECTIONS: tuple= (
    (3, 28), (28, 34), (34, 27), (27, 35), (35, 17), # left oval face
    (3, 12), (12, 19), (19, 11), (11, 21), (21, 17), # right oval face

    (26, 29), (29, 30), # left eyebrow

    (23, 32), (32, 31), # left eye down
    (31, 33), (33, 23), # left eye up

    (10, 13), (13, 14), # right eyebrow

    (7, 16), (16, 15), # right eye down
    (15, 18), (18, 7), # rght eye up

    (20, 22), (22, 2), # nose vertical line
    (2, 25), (25, 1), # left half nose
    (1, 9), (9, 2), # rigth half nose

    # mouth
    (8, 6), (6, 24), # down lip edge down
    (24, 0), (0, 8), # up lip edge up
    (8, 5), (5, 24), # up/down lip inner a
    (24, 4), (4, 8), # up/down lip inner b
)
WORTHY_FACE_IDX: tuple= (
    0, 2, 4, 10, 13, 14, 17, 33, 61, 64, 70, 93, 103,
    105, 107, 133, 145, 152, 159, 162, 168, 172, 195,
    263, 291, 294, 300, 323, 332, 334, 336, 362, 374,
    386, 389, 397
)

# before use of POSE_CONNECTIONS modify landmark 1st
# modify to use index to be used only: 11,12,13,14,15,16,23,24
# so new index: 0,1,2,3,4,5,6,7
POSE_CONNECTIONS: tuple= ((0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (6, 7), (0, 6), (1, 7))
WORTHY_POSE_IDX: tuple= (11,12,13,14,15,16,23,24)

HAND_CONNECTIONS: tuple= (
    (0, 1), (0, 5), (9, 13), (13, 17), (5, 9), (0, 17), # palm connections
    (1, 2), (2, 3), (3, 4),           # thumb finger connections
    (5, 6), (6, 7), (7, 8),           # index finger connections
    (9, 10), (10, 11), (11, 12),      # middle finger connections
    (13, 14), (14, 15), (15, 16),     # ring finger connections
    (17, 18), (18, 19), (19, 20)      # pinky finger connections
)
Q_W_FACE: int= len(WORTHY_FACE_IDX)
Q_W_POSE: int= len(WORTHY_POSE_IDX)
Q_W_HAND: int= 21
MPH_fph: Holistic= Holistic(
    static_image_mode=True,
    model_complexity=2,
    min_detection_confidence=0.55,
    min_tracking_confidence=0.55,
)


def get_face_from86(landmark: np.ndarray) -> np.ndarray:
    return landmark[..., :36, :].copy()
def get_pose_from86(landmark: np.ndarray) -> np.ndarray:
    return landmark[..., 36:36+8, :].copy()
def get_left_hand_from86(landmark: np.ndarray) -> np.ndarray:
    return landmark[..., 36+8:36+8+21, :].copy()
def get_right_hand_from86(landmark: np.ndarray) -> np.ndarray:
    return landmark[..., -21:, :].copy()
def part1_beGreaterThanOrEqual0_and_lessThanOrEqual1(landmarks: list[tuple[float, float]]) -> list[tuple[float, float]]:
    # xs, ys= zip(*landmarks)
    xs= list(map(lambda el: el[0], landmarks))
    ys= list(map(lambda el: el[1], landmarks))
    min_x, min_y= min(xs), min(ys)
    xNeedForward: bool= min_x<0.0
    yNeedForward: bool= min_y<0.0
    if xNeedForward or yNeedForward:
        landmarks= [(
            x -min_x    if xNeedForward    else x,
            y -min_y    if yNeedForward    else y
        ) for x, y in landmarks]
    del xs, ys, min_x, min_y, xNeedForward, yNeedForward

    max_xy: float= max(
        max(x for x, _ in landmarks),
        max(y for _, y in landmarks)
    )
    if max_xy>1:
        landmarks= [(
            x/max_xy,
            y/max_xy
        ) for x, y in landmarks]

    return landmarks
def part2_beSquareRatioOnImage(landmarks: list[tuple[float, float]], original_shape: tuple[int, int]) -> list[tuple[float, float]]:
    height, width= original_shape
    if height==width:
        return landmarks

    if width<height: # portrait, change2withRespect2Height
        scale: float= width/height
        return [(
            x*scale,
            y
        ) for x, y in landmarks]

    # landscape, change2withRespect2Width
    scale: float= height/width
    return [(
        x,
        y*scale
    ) for x, y in landmarks]
def part3_zoomInOutForPadding(landmarks: list[tuple[float, float]]) -> list[tuple[float, float]]:
    ### 2) zoom in/out with padding 0.05 each side( with respecting orig aspect ratio )
    # zoom in/out for padding be 10% each side with respect to original aspect ratio
    # ie.:
    # ---- top/bottom pad 0.02, leftSide( fromPerspectiveOfSomeoneReadingThis ) pad 0.02: if wx < hy
    # ---- top pad 0.02, leftSide/right pad 0.02: if hy < wx
    # pad: float= 0.05
    pad: float= 4.0/158.0
    # xs, ys = zip(*landmarks)
    xs: list= list(map(lambda el: el[0], landmarks))
    ys: list= list(map(lambda el: el[1], landmarks))
    # xs= list(filter(lambda el: el!=0, xs))
    # ys= list(filter(lambda el: el!=0, ys))
    if len(xs)==0 or len(ys)==0:
        return landmarks
    min_x, min_y=    min(xs), min(ys)
    max_x, max_y=    max(xs), max(ys)
    scale: float= (1  -2*pad)/max(
        max_x -min_x,
        max_y -min_y
    )
    return [(
        # (x -min_x)    *scale    +pad  if x!=0 else x,
        # (y -min_y)    *scale    +pad  if y!=0 else y
        (x -min_x)    *scale    +pad,
        (y -min_y)    *scale    +pad
    ) for x, y in landmarks]
def part4_centerLandmarkVerticallyHorizontally(landmarks: list[tuple[float, float]]) -> list[tuple[float, float]]:
    ### 3) center landmark with same aspect ratio as original
    # center horizontally and vertically, since done padding then just
    # move to right/down
    # xs, ys = zip(*landmarks)
    xs: list= list(map(lambda el: el[0], landmarks))
    ys: list= list(map(lambda el: el[1], landmarks))
    # xs= list(filter(lambda el: el!=0, xs))
    # ys= list(filter(lambda el: el!=0, ys))
    if len(xs)==0 or len(ys)==0:
        return landmarks
    shift_x: float=  0.5    -(min(xs) +max(xs))  /2
    shift_y: float=  0.5    -(min(ys) +max(ys))  /2

    return [(
        # x +shift_x  if x!=0 else x,
        # y +shift_y  if y!=0 else y
        x +shift_x,
        y +shift_y
    ) for x, y in landmarks]
def normalizeLandmarks(landmarks: list[tuple[float, float]], original_shape: tuple) -> list[tuple[float, float]]:
    '''
    landmarks is an array eg. of shape (86, 2)
    original_shape is tuple (HEIGHT, WIDTH)
    '''
    # lmark_fph.face_landmarks.landmark
    # lmark_fph.pose_landmarks.landmark
    # lmark_fph.left_hand_landmarks.landmark
    # lmark_fph.right_hand_landmarks.landmark
    # logic resize to --> 480 x 480 x 3
    #     0) all coords be greater than|= 0.0 and less than|= 1.0
    #         a) lmarks x,y overwrite to [0.0, 1.0] only
    #         b) has x < 0.0 then ALL_x+abs(min(x_neg)), ie. move right
    #         b) has y < 0.0 then ALL_y+abs(min(y_neg)), ie. move down
    #         c) ALL_coords_x_y/highest_value
    #         d) eg. 1.74 then ALL_coords_x_y/1.74
    #         e) for all be scaled down with same aspect ratio as orig
    #         f) NOW all( x, y ) are 0.0 to 1.0 value only
    #     1) from old img ratio to new square img ratio
    #         a) if owx < ohy: all_x= all_x* (480*owx/ohy)/480
    #         b) if ohy < owx: all_y= all_y* (480*ohy/owx)/480
    #     2) zoom in/out with padding 0.05 each side( with respecting orig aspect ratio )
    #         a) if too far zoom in
    #         b) if too close zoom out
    #         c) goal lowest val 0.05 both(x,y) .ie padding
    #         d) goal highest val 0.95 both(x,y)
    #         e) ie. max(lm_wx, lm_hy) == 0.9
    #     3) center landmark with same aspect ratio as original
    #         a) min_wx_hy= min( wx, hy ); max_wx_hy= max( wx, hy )
    #         b) min_wx_hy as mn; max_wx_hy as mx
    #         c) if mn is wx, all X +( (mx-mn)/(mx*2) )
    #         d) if mn is hy, all Y +( (mx-mn)/(mx*2) )
    assert 1<len(original_shape) # incorrect use of normalizeLandmarks(...), mandatory 1<len(original_shape)
    landmarks= part1_beGreaterThanOrEqual0_and_lessThanOrEqual1(landmarks)
    landmarks= part2_beSquareRatioOnImage(
        landmarks,
        (original_shape[0], original_shape[1])
    )
    landmarks= part3_zoomInOutForPadding(landmarks)
    landmarks= part4_centerLandmarkVerticallyHorizontally(landmarks)


    return landmarks
def normalizeWorthyLandmarkWrapper(
    landmarks: list[tuple[float, float]], # order --> face_pose_left_right_hand
    original_shape: tuple,
    hasLandmarks: dict
) -> list[tuple[float, float]]:
    if not (hasLandmarks[KEY_FACE] or hasLandmarks[KEY_POSE] or hasLandmarks[KEY_LHAND] or hasLandmarks[KEY_RHAND]):
        return landmarks
    norm: list= []
    if hasLandmarks[KEY_FACE]:
        norm.extend(landmarks[
            :len(WORTHY_FACE_IDX)
        ])
    if hasLandmarks[KEY_POSE]:
        norm.extend(landmarks[
            len(WORTHY_FACE_IDX):
            len(WORTHY_FACE_IDX) +len(WORTHY_POSE_IDX)
        ])
    if hasLandmarks[KEY_LHAND]:
        norm.extend(landmarks[
            len(WORTHY_FACE_IDX) +len(WORTHY_POSE_IDX):
            len(WORTHY_FACE_IDX) +len(WORTHY_POSE_IDX) +Q_W_HAND
        ])
    if hasLandmarks[KEY_RHAND]:
        norm.extend(landmarks[
            len(WORTHY_FACE_IDX) +len(WORTHY_POSE_IDX) +Q_W_HAND:
        ])
    norm= normalizeLandmarks(landmarks=norm, original_shape=original_shape)

    out_landmark: list= []
    # -- face landmarks --
    if hasLandmarks[KEY_FACE]:
        out_landmark.extend(norm[:len(WORTHY_FACE_IDX)])
    else:
        out_landmark.extend(np.zeros(
            (
                len(WORTHY_FACE_IDX),
                2
            )).tolist()
        )

    # -- pose landmarks --
    if hasLandmarks[KEY_POSE]:
        if hasLandmarks[KEY_FACE]:
            out_landmark.extend(norm[
                len(WORTHY_FACE_IDX):
                len(WORTHY_FACE_IDX) +len(WORTHY_POSE_IDX)
            ])
        else:
            out_landmark.extend(norm[
                :len(WORTHY_POSE_IDX)
            ])
    else:
        out_landmark.extend(np.zeros(
            (
                len(WORTHY_POSE_IDX),
                2
            )).tolist())

    # -- left hand landmarks --
    if hasLandmarks[KEY_LHAND]:
        if hasLandmarks[KEY_FACE] and hasLandmarks[KEY_POSE]:
            out_landmark.extend(norm[
                len(WORTHY_FACE_IDX) +len(WORTHY_POSE_IDX):
                len(WORTHY_FACE_IDX) +len(WORTHY_POSE_IDX) +Q_W_HAND
            ])
        elif hasLandmarks[KEY_FACE]:
            out_landmark.extend(norm[
                len(WORTHY_FACE_IDX):
                len(WORTHY_FACE_IDX) +Q_W_HAND
            ])
        elif hasLandmarks[KEY_POSE]:
            out_landmark.extend(norm[
                len(WORTHY_POSE_IDX):
                len(WORTHY_POSE_IDX) +Q_W_HAND
            ])
        else:
            out_landmark.extend(norm[
                :Q_W_HAND
            ])
    else:
        out_landmark.extend(np.zeros(
            (
                Q_W_HAND,
                2
            )).tolist())

    # -- right hand landmarks --
    if hasLandmarks[KEY_RHAND]:
        if hasLandmarks[KEY_FACE] and hasLandmarks[KEY_POSE] and hasLandmarks[KEY_LHAND]:
            out_landmark.extend(norm[
                len(WORTHY_FACE_IDX) +len(WORTHY_POSE_IDX) +Q_W_HAND:
            ])
        elif hasLandmarks[KEY_FACE] and hasLandmarks[KEY_POSE]:
            out_landmark.extend(norm[
                len(WORTHY_FACE_IDX) +len(WORTHY_POSE_IDX):
            ])
        elif hasLandmarks[KEY_FACE] and hasLandmarks[KEY_LHAND]:
            out_landmark.extend(norm[
                len(WORTHY_FACE_IDX) +Q_W_HAND:
            ])
        elif hasLandmarks[KEY_POSE] and hasLandmarks[KEY_LHAND]:
            out_landmark.extend(norm[
                len(WORTHY_POSE_IDX) +Q_W_HAND:
            ])
        elif hasLandmarks[KEY_FACE]:
            out_landmark.extend(norm[
                len(WORTHY_FACE_IDX):
            ])
        elif hasLandmarks[KEY_POSE]:
            out_landmark.extend(norm[
                len(WORTHY_POSE_IDX):
            ])
        elif hasLandmarks[KEY_LHAND]:
            out_landmark.extend(norm[
                Q_W_HAND:
            ])
        else:
            out_landmark.extend(norm)
    else:
        out_landmark.extend(np.zeros(
            (
                Q_W_HAND,
                2
            )).tolist())

    # out_landmark shape:
    # (
    #     len(WORTHY_FACE_IDX)
    #     +len(WORTHY_POSE_IDX)
    #     +QUANTITY_HAND_LMARK *2,
    #     2
    # )
    return out_landmark # ie. output shape (86, 2)
def isOkPlot(coord: tuple) -> bool:
    # x and y coordinates
    # mandatory be greater than or equal to Zero
    # and less than or equal to One
    return coord[0]<=1.0 and coord[1]<=1.0 and 0.0<=coord[0] and 0.0<=coord[1]
def drawSkeletonImg(image: np.ndarray, \
                    lmark_coordinates: list, \
                    connections_idxs: tuple, \
                    thick: int=2, \
                    color_line: tuple|None=None, \
                    color_dot: tuple|None=None) -> np.ndarray:
    img_wh: dict= {"wx": image.shape[1], "hy": image.shape[0]}


    # drawing the lines between 2 landmark connections
    if color_line!=None or color_dot!=None:
        for lmark_idx_pair in connections_idxs:
            pA: tuple= (
                lmark_coordinates[  lmark_idx_pair[0]  ][0], # x
                lmark_coordinates[  lmark_idx_pair[0]  ][1]  # y
            )
            pB: tuple= (
                lmark_coordinates[  lmark_idx_pair[1]  ][0], # x
                lmark_coordinates[  lmark_idx_pair[1]  ][1]  # y
            )
            if isOkPlot(pA) and isOkPlot(pB):
                if color_dot!=None:
                    cv2.circle(
                        img=image,
                        center=(
                            int(pA[0]*img_wh['wx']),
                            int(pA[1]*img_wh['hy'])
                        ),
                        radius=0,
                        color=color_dot,
                        thickness=thick*2
                    )
                    cv2.circle(
                        img=image,
                        center=(
                            int(pB[0]*img_wh['wx']),
                            int(pB[1]*img_wh['hy'])
                        ),
                        radius=0,
                        color=color_dot,
                        thickness=thick*2
                    )
                if color_line!=None:
                    cv2.line(
                        img=image,
                        pt1=(int(pA[0]*img_wh['wx']), int(pA[1]*img_wh['hy'])),
                        pt2=(int(pB[0]*img_wh['wx']), int(pB[1]*img_wh['hy'])),
                        color=color_line,
                        thickness=thick
                    )
            else:
                raise NotImplementedError("Has landmark_coordinate<0.0 or 1.0<landmark_coordinate which is not allowed, it should be 0.0<= landmark_coordinate <=1.0, on both x and y coordinates")
            del pA
            del pB
    return image
def drawFacePoseHandFromLM(img_write_to: np.ndarray, landmark: list[tuple[float, float]], hasLandmark: dict) -> np.ndarray:
    # ---- face landmarks ----
    if hasLandmark[KEY_FACE]:
        img_write_to= drawSkeletonImg(
            image=img_write_to,
            lmark_coordinates=get_face_from86(np.array(landmark)).tolist(),
            connections_idxs=FACE_CONNECTIONS,
            thick=1,
            color_dot=None,
            color_line=(0, 153, 0), # 153/255= 0.6
        )

    # ---- pose landmarks ----
    if hasLandmark[KEY_POSE]:
        img_write_to= drawSkeletonImg(
            image=img_write_to,
            lmark_coordinates=get_pose_from86(np.array(landmark)).tolist(),
            connections_idxs=POSE_CONNECTIONS,
            thick=1,
            color_dot=None,
            color_line=(0, 0, 153), # 153/255= 0.6
        )

    # ---- left hand landmarks ----
    if hasLandmark[KEY_LHAND]:
        img_write_to= drawSkeletonImg(
            image=img_write_to,
            lmark_coordinates=get_left_hand_from86(np.array(landmark)).tolist(),
            connections_idxs=HAND_CONNECTIONS,
            thick=1,
            color_dot=None,
            color_line=(255, 255, 255)
        )

    # ---- right hand landmarks ----
    if hasLandmark[KEY_RHAND]:
        img_write_to= drawSkeletonImg(
            image=img_write_to,
            lmark_coordinates=get_right_hand_from86(np.array(landmark)).tolist(),
            connections_idxs=HAND_CONNECTIONS,
            thick=1,
            color_dot=None,
            color_line=(153, 204, 204), # 204/255= 0.8
        )

    # HERE ORDER OF LANDMARKS
    # order of landmarks [...face..., ...pose..., ...left_hand..., ...right_hand...]
    # return tuple(ndarray, list_of_shape_86_2)
    return img_write_to
def extract_lm_from_mph(lmark_mph, orig_shape: tuple) -> list[tuple[float, float]]:
    landmark__face_pose_left_right_hand: list= np.zeros((
        Q_W_FACE +Q_W_POSE +(Q_W_HAND*2),
        2
    )).tolist()
    if lmark_mph.face_landmarks!=None \
        or lmark_mph.pose_landmarks!=None \
        or lmark_mph.left_hand_landmarks!=None \
        or lmark_mph.right_hand_landmarks!=None:
        landmark__face_pose_left_right_hand= list()
        # here possible -2.0<= i[1].x <=2.0, mostly on pose
        # here possible -2.0<= i[1].y <=2.0, mostly on pose
        # that's why next force be 0.0<= all <=1.0

        # ---- face landmarks ----
        if lmark_mph.face_landmarks != None:
            for idx, el in enumerate(lmark_mph.face_landmarks.landmark):
                if idx in WORTHY_FACE_IDX:
                    landmark__face_pose_left_right_hand.append((  el.x, el.y  ))
        else:
            landmark__face_pose_left_right_hand.extend(np.zeros((len(WORTHY_FACE_IDX), 2)).tolist())

        # ---- pose landmarks ----
        if lmark_mph.pose_landmarks != None:
            for idx, el in enumerate(lmark_mph.pose_landmarks.landmark):
                if idx in WORTHY_POSE_IDX:
                    landmark__face_pose_left_right_hand.append((  el.x, el.y  ))
        else:
            landmark__face_pose_left_right_hand.extend(np.zeros((len(WORTHY_POSE_IDX), 2)).tolist())

        # ---- left hand landmarks ----
        if lmark_mph.left_hand_landmarks != None:
            for el in lmark_mph.left_hand_landmarks.landmark:
                landmark__face_pose_left_right_hand.append((  el.x, el.y  ))
        else:
            landmark__face_pose_left_right_hand.extend(np.zeros((Q_W_HAND, 2)).tolist())

        # ---- right hand landmarks ----
        if lmark_mph.right_hand_landmarks != None:
            for el in lmark_mph.right_hand_landmarks.landmark:
                landmark__face_pose_left_right_hand.append((  el.x, el.y  ))
        else:
            landmark__face_pose_left_right_hand.extend(np.zeros((Q_W_HAND, 2)).tolist())


        landmark__face_pose_left_right_hand= normalizeWorthyLandmarkWrapper(
            landmark__face_pose_left_right_hand,
            orig_shape,
            {
                KEY_FACE: lmark_mph.face_landmarks != None,
                KEY_POSE: lmark_mph.pose_landmarks != None,
                KEY_LHAND: lmark_mph.left_hand_landmarks != None,
                KEY_RHAND: lmark_mph.right_hand_landmarks != None,
            }
        )
    # return list of length 86, each is tuple of length 2
    return landmark__face_pose_left_right_hand


def apply_clahe(image_rgb: cv2.typing.MatLike) -> cv2.typing.MatLike:
    '''
    image_rgb, 3D data,
    CLAHE, Contrast Limited Adaptive Histogram Equalization
    ie. have more contrast on image
    -------------------------------
    returned is image in rgb also
    '''
    light, a, b= cv2.split(
        cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    )
    clahe= cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8,8)).apply(light)
    return cv2.cvtColor(
        cv2.merge((clahe, a, b)),
        cv2.COLOR_LAB2RGB
    )


def ann_atleast1hand(annotation: dict) -> bool:
    return annotation[KEY_FACE] and \
           annotation[KEY_POSE] and \
           ( annotation[KEY_LHAND] or \
           annotation[KEY_RHAND] )


def atleast1hand(mph_result) -> bool:
    return mph_result.face_landmarks != None and \
           mph_result.pose_landmarks != None and \
           ( mph_result.left_hand_landmarks != None or \
           mph_result.right_hand_landmarks != None )


def extract_lm_from_video(video_filename: str) -> tuple[
    list[list[tuple[float, float]]],
    list[dict],
]:
    '''
    video_filename, eg. file.mp4
    --------------
    return a tuple of (out_landmarks, out_annotations)
    '''
    video_data: cv2.VideoCapture= cv2.VideoCapture(f"{VIDEO_DIR /video_filename}")
    out_landmarks: list[list[tuple[float, float]]]= []
    out_annotations: list[dict]= []
    for _ in range(int(video_data.get(cv2.CAP_PROP_FRAME_COUNT))):
        has_img, image= video_data.read()
        if has_img:
            image= cv2.cvtColor(src=image, code=cv2.COLOR_BGR2RGB)
            if USE_CLAHE:
                image= apply_clahe(image)
            mph_result: Any= MPH_fph.process(image)
            norm_landmarks: list[tuple[float, float]]= extract_lm_from_mph(
                lmark_mph=mph_result,
                orig_shape=image.shape
            ) # list of shape (86, 2)
            if len(out_landmarks) == 0 or atleast1hand(mph_result):
                out_landmarks.append(norm_landmarks)
                out_annotations.append({
                    KEY_FACE: mph_result.face_landmarks != None,
                    KEY_POSE: mph_result.pose_landmarks != None,
                    KEY_LHAND: mph_result.left_hand_landmarks != None,
                    KEY_RHAND: mph_result.right_hand_landmarks != None,
                })
            # elif not atleast1hand(mph_result) and USE_MOST_RECENT:
            # due2above false -> no hands
            elif USE_MOST_RECENT:
                out_landmarks.append([(float(el[0]), float(el[1])) for el in out_landmarks[-1]])
                out_annotations.append({
                    KEY_FACE: bool(out_annotations[-1][KEY_FACE]),
                    KEY_POSE: bool(out_annotations[-1][KEY_POSE]),
                    KEY_LHAND: bool(out_annotations[-1][KEY_LHAND]),
                    KEY_RHAND: bool(out_annotations[-1][KEY_RHAND]),
                })

            else:
                out_landmarks.append(norm_landmarks)
                out_annotations.append({
                    KEY_FACE: mph_result.face_landmarks != None,
                    KEY_POSE: mph_result.pose_landmarks != None,
                    KEY_LHAND: mph_result.left_hand_landmarks != None,
                    KEY_RHAND: mph_result.right_hand_landmarks != None,
                })
            # else:
            #     # -- use most recent, only if current not exist --
            #     # -- eg. say current has face but not pose and hand
            #     # ---- so use current face but use past most recent
            #     # ---- pose and hands
            #     new_landmark: list= []
            #     new_annotation: dict= {
            #         KEY_FACE: False,
            #         KEY_POSE: False,
            #         KEY_LHAND: False,
            #         KEY_RHAND: False,
            #     }
            #     if mph_result.face_landmarks == None:
            #         new_landmark.extend(get_face_from86(np.array(out_landmarks[-1])).tolist())
            #         new_annotation[KEY_FACE]= out_annotations[-1][KEY_FACE]
            #     else:
            #         new_landmark.extend(get_face_from86(np.array(norm_landmarks)).tolist())
            #         new_annotation[KEY_FACE]= True
            #
            #     if mph_result.pose_landmarks == None:
            #         new_landmark.extend(get_pose_from86(np.array(out_landmarks[-1])).tolist())
            #         new_annotation[KEY_POSE]= out_annotations[-1][KEY_POSE]
            #     else:
            #         new_landmark.extend(get_pose_from86(np.array(norm_landmarks)).tolist())
            #         new_annotation[KEY_POSE]= True
            #
            #     if mph_result.left_hand_landmarks == None:
            #         new_landmark.extend(get_left_hand_from86(np.array(out_landmarks[-1])).tolist())
            #         new_annotation[KEY_LHAND]= out_annotations[-1][KEY_LHAND]
            #     else:
            #         new_landmark.extend(get_left_hand_from86(np.array(norm_landmarks)).tolist())
            #         new_annotation[KEY_LHAND]= True
            #
            #     if mph_result.right_hand_landmarks == None:
            #         new_landmark.extend(get_right_hand_from86(np.array(out_landmarks[-1])).tolist())
            #         new_annotation[KEY_RHAND]= out_annotations[-1][KEY_RHAND]
            #     else:
            #         new_landmark.extend(get_right_hand_from86(np.array(norm_landmarks)).tolist())
            #         new_annotation[KEY_RHAND]= True
            #     out_landmarks.append(new_landmark)
            #     out_annotations.append(new_annotation)
    video_data.release()

    return (out_landmarks, out_annotations)


def check_startend(a_video: dict, q_imgs: int, show_prob: bool= False) -> bool:
    if a_video[KEY_IMGSTART] < -1 or a_video[KEY_IMGSTART] == 0 or a_video[KEY_IMGSTART] >= q_imgs:
        if show_prob:
            print(
                "problem: start should only be -1 or 1 but less than quantity of images.\n" +
                f"start( {a_video[KEY_IMGSTART]} ) on {a_video[KEY_FILE]}"
            )
        return False

    if a_video[KEY_IMGEND] < -1 or a_video[KEY_IMGEND] == 0 or q_imgs < a_video[KEY_IMGEND]:
        if show_prob:
            print(
                "problem: end should only be -1 or 1 but less than quantity of images.\n" +
                f"end( {a_video[KEY_IMGEND]} ) on {a_video[KEY_FILE]}"
            )
        return False

    if a_video[KEY_IMGEND] <= a_video[KEY_IMGSTART] and a_video[KEY_IMGSTART] != -1:
        if show_prob:
            print(
                "problem: end should should be greater than start.\n" +
                f"start {a_video[KEY_IMGSTART]} -- end( {a_video[KEY_IMGEND]} ) --> {a_video[KEY_FILE]}"
            )
        return False

    if a_video[KEY_IMGSTART] == -1 and a_video[KEY_IMGEND] != -1:
        if show_prob:
            print(
                "problem: both start and end should be -1 if the other is -1.\n" +
                f"start {a_video[KEY_IMGSTART]} -- end( {a_video[KEY_IMGEND]} ) --> {a_video[KEY_FILE]}"
            )
        return False
    if a_video[KEY_IMGSTART] != -1 and a_video[KEY_IMGEND] == -1:
        if show_prob:
            print(
                "problem: both start and end should be -1 if the other is -1.\n" +
                f"start {a_video[KEY_IMGSTART]} -- end( {a_video[KEY_IMGEND]} ) --> {a_video[KEY_FILE]}"
            )
        return False

    return True


def process_videos_ds(
    landmark_dir: Path,
    skeleton_dir: Path,
    show_progress: bool,
    use_all_imgs: bool=True
) -> tuple[list[dict], list[dict]]:
    ds_landmark: list[dict]= []
    ds_skeleton: list[dict]= []
    for idx_gloss, a_gloss in enumerate(VIDEO_LIST):
        if show_progress:
            print(
                f"Currently processing --> {a_gloss[KEY_G]} --> " +
                f"{idx_gloss+1} / {len(VIDEO_LIST)} --> " +
                f"{float(idx_gloss/len(VIDEO_LIST)*100):.4f} %..."
            )

        ds_landmark.append({
            KEY_G: a_gloss[KEY_G],
            KEY_TRAIN: [],
            KEY_VAL: [],
            KEY_TEST: [],
        })
        ds_skeleton.append({
            KEY_G: a_gloss[KEY_G],
            KEY_TRAIN: [],
            KEY_VAL: [],
            KEY_TEST: [],
        })
        for a_split, q_min_vids in zip(
            (KEY_TRAIN, KEY_VAL, KEY_TEST),
            (Q_TRAIN,   Q_VAL,   Q_TEST)
        ):
            if show_progress:
                print(f"    processing {a_split}...")

            assert q_min_vids <= len(a_gloss[a_split]), 'violates quantity videos minimum.'
            for a_video in a_gloss[a_split]:
                video_landmarks, video_annotations= extract_lm_from_video(a_video[KEY_FILE])
                assert len(video_landmarks) == len(video_annotations)
                assert check_startend(
                    a_video=a_video,
                    q_imgs=len(video_annotations),
                    show_prob=True,
                )
                if not use_all_imgs:
                    assert a_video[KEY_IMGSTART] != -1, f"problem: start: {a_video[KEY_IMGSTART]} -> {a_video[KEY_FILE]}"
                    assert a_video[KEY_IMGEND]   != -1, f"problem: end: {    a_video[KEY_IMGEND]} -> {a_video[KEY_FILE]}"

                if use_all_imgs or (a_video[KEY_IMGSTART] == -1 and a_video[KEY_IMGEND] == -1):
                    pfolder_name: str= f"{a_gloss[KEY_G]}_{str(a_video[KEY_FILE][:-4]).replace(' ', '_')}_0001_{str(len(video_annotations)).zfill(4)}"
                    landmark_abs_folder: Path= landmark_dir /pfolder_name
                    skeleton_abs_folder: Path= skeleton_dir /pfolder_name
                    landmark_abs_folder.mkdir()
                    skeleton_abs_folder.mkdir()
                    ds_landmark[-1][a_split].append({
                        KEY_PFOLDER: pfolder_name,
                        KEY_LANDMARK: [],
                    })
                    ds_skeleton[-1][a_split].append({
                        KEY_PFOLDER: pfolder_name,
                        KEY_SKELETON: [],
                    })
                    for idx_init0 in range(len(video_annotations)):
                        landmark_skeleton_prefix: str= str(idx_init0+1).zfill(8)
                        landmark: list[tuple[float, float]]=   video_landmarks[   idx_init0]
                        annotation: dict=                      video_annotations[ idx_init0]
                        with open(f"{landmark_abs_folder /landmark_skeleton_prefix}.npy", 'wb') as f:
                            np.save(f, np.array(landmark))
                        cv2.imwrite(
                            filename=f"{skeleton_abs_folder /landmark_skeleton_prefix}.jpg",
                            img=drawFacePoseHandFromLM(
                                img_write_to=np.zeros( (IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8 ),
                                landmark=landmark,
                                hasLandmark=annotation,
                            ),
                        )
                        ds_landmark[-1][a_split][-1][KEY_LANDMARK].append({
                            KEY_FILE: f"{landmark_skeleton_prefix}.npy",
                            KEY_FACE: annotation[KEY_FACE],
                            KEY_POSE: annotation[KEY_POSE],
                            KEY_LHAND: annotation[KEY_LHAND],
                            KEY_RHAND: annotation[KEY_RHAND],
                        })
                        ds_skeleton[-1][a_split][-1][KEY_SKELETON].append({
                            KEY_FILE: f"{landmark_skeleton_prefix}.jpg",
                            KEY_FACE: annotation[KEY_FACE],
                            KEY_POSE: annotation[KEY_POSE],
                            KEY_LHAND: annotation[KEY_LHAND],
                            KEY_RHAND: annotation[KEY_RHAND],
                        })
                else:
                    assert a_video[KEY_IMGSTART] != -1
                    assert a_video[KEY_IMGSTART] < a_video[KEY_IMGEND]
                    assert 0 < a_video[KEY_IMGSTART] < len(video_annotations)
                    assert 0 < a_video[KEY_IMGEND]  <= len(video_annotations)

                    pfolder_name: str= f"{a_gloss[KEY_G]}_{str(a_video[KEY_FILE][:-4]).replace(' ', '_')}_{str(a_video[KEY_IMGSTART]).zfill(4)}_{str(a_video[KEY_IMGEND]).zfill(4)}"
                    landmark_abs_folder: Path= landmark_dir /pfolder_name
                    skeleton_abs_folder: Path= skeleton_dir /pfolder_name
                    landmark_abs_folder.mkdir()
                    skeleton_abs_folder.mkdir()
                    ds_landmark[-1][a_split].append({
                        KEY_PFOLDER: pfolder_name,
                        KEY_LANDMARK: [],
                    })
                    ds_skeleton[-1][a_split].append({
                        KEY_PFOLDER: pfolder_name,
                        KEY_SKELETON: [],
                    })
                    for idx_init0 in range(a_video[KEY_IMGEND] -a_video[KEY_IMGSTART]+1):
                        landmark_skeleton_prefix: str= str(idx_init0+1).zfill(8)
                        landmark: list[tuple[float, float]]=   video_landmarks[   a_video[KEY_IMGSTART]-1   +idx_init0]
                        annotation: dict=                      video_annotations[ a_video[KEY_IMGSTART]-1   +idx_init0]
                        with open(f"{landmark_abs_folder /landmark_skeleton_prefix}.npy", 'wb') as f:
                            np.save(f, np.array(landmark))
                        cv2.imwrite(
                            filename=f"{skeleton_abs_folder /landmark_skeleton_prefix}.jpg",
                            img=drawFacePoseHandFromLM(
                                img_write_to=np.zeros( (IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8 ),
                                landmark=landmark,
                                hasLandmark=annotation,
                            ),
                        )
                        ds_landmark[-1][a_split][-1][KEY_LANDMARK].append({
                            KEY_FILE: f"{landmark_skeleton_prefix}.npy",
                            KEY_FACE: annotation[KEY_FACE],
                            KEY_POSE: annotation[KEY_POSE],
                            KEY_LHAND: annotation[KEY_LHAND],
                            KEY_RHAND: annotation[KEY_RHAND],
                        })
                        ds_skeleton[-1][a_split][-1][KEY_SKELETON].append({
                            KEY_FILE: f"{landmark_skeleton_prefix}.jpg",
                            KEY_FACE: annotation[KEY_FACE],
                            KEY_POSE: annotation[KEY_POSE],
                            KEY_LHAND: annotation[KEY_LHAND],
                            KEY_RHAND: annotation[KEY_RHAND],
                        })
        if show_progress:
            print()
    return (ds_landmark, ds_skeleton)


def process2extract_startend(
    landmark_annotations: list[dict],
    from_landmark_dir: Path,
    from_skeleton_dir: Path,

    annotations: list[dict],
    to_landmark_dir: Path,
    to_skeleton_dir: Path,

    show_progress: bool,
) -> tuple[list[dict], list[dict]]:
    assert len(landmark_annotations) == len(annotations)

    ds_landmark: list[dict]= []
    ds_skeleton: list[dict]= []
    for idx_gloss, lm_gloss, se_gloss in zip(
        range(len(annotations)),
        landmark_annotations,
        annotations
    ):
        assert lm_gloss[KEY_G] == se_gloss[KEY_G]
        if show_progress:
            print(
                f"Currently processing --> {se_gloss[KEY_G]} --> " +
                f"{idx_gloss+1} / {len(annotations)} --> " +
                f"{float(idx_gloss/len(annotations)*100):.4f} %..."
            )

        ds_landmark.append({
            KEY_G: se_gloss[KEY_G],
            KEY_TRAIN: [],
            KEY_VAL: [],
            KEY_TEST: [],
        })
        ds_skeleton.append({
            KEY_G: se_gloss[KEY_G],
            KEY_TRAIN: [],
            KEY_VAL: [],
            KEY_TEST: [],
        })
        assert len(lm_gloss[KEY_TRAIN]) == len(se_gloss[KEY_TRAIN])
        assert len(lm_gloss[KEY_VAL])   == len(se_gloss[KEY_VAL])
        assert len(lm_gloss[KEY_TEST])  == len(se_gloss[KEY_TEST])

        for a_split, q_min_vids in zip(
            (KEY_TRAIN, KEY_VAL, KEY_TEST),
            (Q_TRAIN,   Q_VAL,   Q_TEST)
        ):
            if show_progress:
                print(f"    processing {a_split}...")

            assert q_min_vids <= len(se_gloss[a_split]), 'violates quantity videos minimum.'
            for lm_video, se_video in zip(lm_gloss[a_split], se_gloss[a_split]):
                assert 0 < se_video[KEY_IMGSTART] < se_video[KEY_IMGEND]
                assert se_video[KEY_IMGEND] <= len(lm_video[KEY_LANDMARK])

                pfolder_name: str= f"{se_gloss[KEY_G]}_{str(se_video[KEY_FILE][:-4]).replace(' ', '_')}_{str(se_video[KEY_IMGSTART]).zfill(4)}_{str(se_video[KEY_IMGEND]).zfill(4)}"
                landmark_abs_folder: Path= to_landmark_dir /pfolder_name
                skeleton_abs_folder: Path= to_skeleton_dir /pfolder_name
                landmark_abs_folder.mkdir()
                skeleton_abs_folder.mkdir()
                ds_landmark[-1][a_split].append({
                    KEY_PFOLDER: pfolder_name,
                    KEY_LANDMARK: [],
                })
                ds_skeleton[-1][a_split].append({
                    KEY_PFOLDER: pfolder_name,
                    KEY_SKELETON: [],
                })
                for idx_init0 in range(se_video[KEY_IMGEND] -se_video[KEY_IMGSTART]+1):
                    landmark_skeleton_prefix: str= str(idx_init0+1).zfill(8)
                    an_img_details: dict= lm_video[KEY_LANDMARK][se_video[KEY_IMGSTART]-1+idx_init0]

                    copyfile(
                        src=str(from_landmark_dir /lm_video[KEY_PFOLDER] /an_img_details[KEY_FILE]),
                        dst=str(landmark_abs_folder /f"{landmark_skeleton_prefix}.npy"),
                    )
                    copyfile(
                        src=str(from_skeleton_dir /lm_video[KEY_PFOLDER] /f"{an_img_details[KEY_FILE][:-4]}.jpg"),
                        dst=str(skeleton_abs_folder /f"{landmark_skeleton_prefix}.jpg"),
                    )
                    ds_landmark[-1][a_split][-1][KEY_LANDMARK].append({
                        KEY_FILE: f"{landmark_skeleton_prefix}.npy",
                        KEY_FACE:  an_img_details[KEY_FACE],
                        KEY_POSE:  an_img_details[KEY_POSE],
                        KEY_LHAND: an_img_details[KEY_LHAND],
                        KEY_RHAND: an_img_details[KEY_RHAND],
                    })
                    ds_skeleton[-1][a_split][-1][KEY_SKELETON].append({
                        KEY_FILE: f"{landmark_skeleton_prefix}.jpg",
                        KEY_FACE:  an_img_details[KEY_FACE],
                        KEY_POSE:  an_img_details[KEY_POSE],
                        KEY_LHAND: an_img_details[KEY_LHAND],
                        KEY_RHAND: an_img_details[KEY_RHAND],
                    })
        if show_progress:
            print()
    return (ds_landmark, ds_skeleton)


def do_all_files_exist(show_msg: bool) -> bool:
    err_msg: list[str]= []

    for a_gloss in VIDEO_LIST:
        if show_msg:
            print(f"{a_gloss[KEY_G]} quantity videos")
        for a_split, count_min in zip(
            (KEY_TRAIN, KEY_VAL, KEY_TEST),
            (Q_TRAIN,   Q_VAL,   Q_TEST)
        ):
            if show_msg:
                print(f"    {a_split}: {len(a_gloss[a_split])}")
            if len(a_gloss[a_split]) < count_min:
                err_msg.append(
                    f"{a_gloss[KEY_G]} --> {a_split} only has " +
                    f"{len(a_gloss[a_split])} videos --> need {count_min} videos"
                )
            for a_video in a_gloss[a_split]:
                if not (VIDEO_DIR /a_video[KEY_FILE]).exists():
                    err_msg.append(
                        f"-- video -- NE --> {a_video[KEY_FILE]} " +
                        f"not exist on {a_split}"
                    )
                if a_video[KEY_IMGSTART] != -1 and a_video[KEY_IMGSTART] < 1:
                    err_msg.append(
                        f"-- video -- start NOT VALID --> {a_video[KEY_FILE]} " +
                        f"--> got {a_video[KEY_IMGSTART]}, but should " +
                        "only be -1 or greater than 0"
                    )
                if a_video[KEY_IMGEND] != -1 and a_video[KEY_IMGEND] < 1:
                    err_msg.append(
                        f"-- video -- end NOT VALID --> {a_video[KEY_FILE]} " +
                        f"--> got {a_video[KEY_IMGEND]}, but should " +
                        "only be -1 or greater than 0"
                    )
                if a_video[KEY_IMGEND] < a_video[KEY_IMGSTART] < 1:
                    err_msg.append(
                        f"-- video -- start-end NOT VALID --> {a_video[KEY_FILE]} " +
                        f"--> got start {a_video[KEY_IMGSTART]} " +
                        f"--> got end {a_video[KEY_IMGEND]}"
                    )
        if show_msg:
            print()
    if show_msg and len(err_msg) != 0:
        print('----------------------------------')
        print('-- Problem exist on video files --')
        for a_msg in err_msg:
            print(a_msg)
    elif show_msg and len(err_msg) == 0:
        print('-- all good, all videos exists --')

    return len(err_msg) == 0


def init_dirs(dirs2create: list[Path]) -> None:
    for a_path in dirs2create:
        if a_path.exists():
            raise NotImplementedError(f"Please delete {a_path}, this will be created for you.")
        a_path.mkdir()


def create_video_annotations() -> None:
    if not WHOLE_VID_DIR.exists():
        WHOLE_VID_DIR.mkdir()
    init_dirs([
        WHOLE_VID_LANDMARK_DIR,
        WHOLE_VID_SKELETON_DIR,
    ])

    ds_landmark, ds_skeleton= process_videos_ds(
        landmark_dir=WHOLE_VID_LANDMARK_DIR,
        skeleton_dir=WHOLE_VID_SKELETON_DIR,
        show_progress=True,
        use_all_imgs=True,
    )
    with open(f"{WHOLE_VID_DIR /"landmark.json"}", 'w') as f:
        writeJson(ds_landmark, f, indent=4)
    with open(f"{WHOLE_VID_DIR /"skeleton.json"}", 'w') as f:
        writeJson(ds_skeleton, f, indent=4)


def create_startend_video_annotations() -> None:
    assert WHOLE_VID_LANDMARK_DIR.exists()
    assert WHOLE_VID_SKELETON_DIR.exists()
    init_dirs([
        SE_LANDMARK_DIR,
        SE_SKELETON_DIR,
    ])

    with open(WHOLE_VID_DIR /'landmark.json', 'r') as f:
        landmark_annotations: list[dict]= loadJson(f)
    ds_landmark, ds_skeleton= process2extract_startend(
        landmark_annotations=landmark_annotations,
        from_landmark_dir=WHOLE_VID_LANDMARK_DIR,
        from_skeleton_dir=WHOLE_VID_SKELETON_DIR,
        annotations=VIDEO_LIST,
        to_landmark_dir=SE_LANDMARK_DIR,
        to_skeleton_dir=SE_SKELETON_DIR,
        show_progress=True,
    )
    with open(f"{DATASET_DIR /"landmark.json"}", 'w') as f:
        writeJson(ds_landmark, f, indent=4)
    with open(f"{DATASET_DIR /"skeleton.json"}", 'w') as f:
        writeJson(ds_skeleton, f, indent=4)


def check_images_n_hands() -> None:
    with open(DATASET_DIR /'landmark.json', 'r') as f:
        lm_annotations: list[dict]= loadJson(f)
    for idx in range(len(lm_annotations)):
        lm_annotations[idx][KEY_TRAIN]= lm_annotations[idx][KEY_TRAIN][:Q_TRAIN]
    is_ok: bool= is_ok_ds_atleast1hand(
        lm_annotations=lm_annotations,
        show_dist=True,
        show_problem=True,
    )
    if is_ok:
        print('---------------------------------------------------------')
        print('-- all videos good -> has at least 1 hand on each images')
        print('---------------------------------------------------------')
    else:
        print('-- has problem on video/s')


def show_videos_fps_distribution() -> None:
    annotations: list[dict]= [el for el in VIDEO_LIST]
    for idx in range(len(annotations)):
        annotations[idx][KEY_TRAIN]= annotations[idx][KEY_TRAIN][:Q_TRAIN]
    get_median_fps(
        annotations=annotations,
        show_dist=True,
    )


def show_videos_quantity_imgs_distribution() -> None:
    with open(DATASET_DIR /'landmark.json', 'r') as f:
        annotations: list[dict]= loadJson(f)
    for idx in range(len(annotations)):
        annotations[idx][KEY_TRAIN]= annotations[idx][KEY_TRAIN][:Q_TRAIN]
    get_median_quantity_imgs(
        annotations=annotations,
        show_dist=True,
    )


def min_images(videos: list[dict]) -> dict:
    q_imgs_list: list[int]= [len(el[KEY_LANDMARK]) for el in videos]
    min_value: int= min(q_imgs_list)

    return {
        'min': min_value,
        'index_video': q_imgs_list.index( min_value )
    }
def max_images(videos: list[dict]) -> dict:
    q_imgs_list: list[int]= [len(el[KEY_LANDMARK]) for el in videos]
    max_value: int= max(q_imgs_list)

    return {
        'max': max_value,
        'index_video': q_imgs_list.index( max_value )
    }
def min_images_hand(videos: list[dict]) -> dict:
    details: dict= {
        'min': 999_999,
        'index_video': -1,
    }
    for idx_video, a_video in enumerate(videos):
        q_images_atleast1hand: int= list(filter(
            lambda x: (x[KEY_LHAND] or x[KEY_RHAND]) and x[KEY_FACE] and x[KEY_POSE],
            a_video[KEY_LANDMARK],
        )).__len__()
        if q_images_atleast1hand<details['min']:
            details= {
                'min': q_images_atleast1hand,
                'index_video': idx_video,
            }

    return details
def max_images_hand(videos: list[dict]) -> dict:
    details: dict= {
        'max': 0,
        'index_video': -1,
    }
    for idx_video, a_video in enumerate(videos):
        q_images_atleast1hand: int= list(filter(
            lambda x: (x[KEY_LHAND] or x[KEY_RHAND]) and x[KEY_FACE] and x[KEY_POSE],
            a_video[KEY_LANDMARK],
        )).__len__()
        if q_images_atleast1hand>details['max']:
            details= {
                'max': q_images_atleast1hand,
                'index_video': idx_video,
            }

    return details
def min_images_2hand(videos: list[dict]) -> dict:
    details: dict= {
        'min': 999_999,
        'index_video': -1,
    }
    for idx_video, a_video in enumerate(videos):
        q_images2hand: int= list(filter(
            lambda x: (x[KEY_LHAND] and x[KEY_RHAND]) and x[KEY_FACE] and x[KEY_POSE],
            a_video[KEY_LANDMARK],
        )).__len__()
        if q_images2hand<details['min']:
            details= {
                'min': q_images2hand,
                'index_video': idx_video,
            }

    return details
def max_images_2hand(videos: list[dict]) -> dict:
    details: dict= {
        'max': 0,
        'index_video': -1,
    }
    for idx_video, a_video in enumerate(videos):
        q_images2hand: int= list(filter(
            lambda x: (x[KEY_LHAND] and x[KEY_RHAND]) and x[KEY_FACE] and x[KEY_POSE],
            a_video[KEY_LANDMARK],
        )).__len__()
        if q_images2hand>details['max']:
            details= {
                'max': q_images2hand,
                'index_video': idx_video,
            }

    return details
def is_ok_ds_atleast1hand(
    lm_annotations: list[dict],
    show_dist: bool,
    show_problem: bool
) -> bool:
    err_msg: list[str]= []
    for a_gloss in lm_annotations:
        for a_split, min_q in zip(
            (KEY_TRAIN, KEY_VAL, KEY_TEST),
            (Q_TRAIN,   Q_VAL,   Q_TEST),
        ):
            q_vids: int= len(a_gloss[a_split])
            assert min_q <= q_vids, f"problem: {a_gloss[KEY_G]} on {a_split} has {q_vids} videos -> should at least be {min_q}"

            if show_dist:
                print(f"{a_gloss[KEY_G]} -- {a_split} -- images count")

                min_imgs: dict= min_images(a_gloss[a_split])
                max_imgs: dict= max_images(a_gloss[a_split])
                print(f"    min images: {min_imgs['min']} @index {min_imgs['index_video']}")
                print(f"    max images: {max_imgs['max']} @index {max_imgs['index_video']}")

                min_imgs= min_images_hand(a_gloss[a_split])
                max_imgs= max_images_hand(a_gloss[a_split])
                print(f"    min images at least 1 hand: {min_imgs['min']} @index {min_imgs['index_video']}")
                print(f"    max images at least 1 hand: {max_imgs['max']} @index {max_imgs['index_video']}")

                min_imgs= min_images_2hand(a_gloss[a_split])
                max_imgs= max_images_2hand(a_gloss[a_split])
                min_msg: str= ''
                if min_imgs['index_video'] == -1 or min_imgs['min'] == 0:
                    min_msg= 'no video that has 2 hands'
                else:
                    min_msg= f"{min_imgs['min']} @index {min_imgs['index_video']}"
                max_msg: str= ''
                if max_imgs['index_video'] == -1 or max_imgs['max'] == 0:
                    max_msg= 'no video that has 2 hands'
                else:
                    max_msg= f"{max_imgs['max']} @index {max_imgs['index_video']}"
                print(f"    min images 2 hand: {min_msg}")
                print(f"    max images 2 hand: {max_msg}")

                print()

            for a_video in a_gloss[a_split]:
                for an_img_detail in a_video[KEY_LANDMARK]:
                    if not ann_atleast1hand(an_img_detail):
                        err_msg.append(f"problem: {a_video[KEY_PFOLDER]} has {an_img_detail[KEY_FILE]} -> no hand")
    if show_problem and 0 < len(err_msg):
        for msg in err_msg:
            print(msg)

    return 0 == len(err_msg)


def get_median_fps(annotations: list[dict], show_dist: bool=False) -> float:
    distribution_fps: list[dict]= []

    for a_gloss in annotations:
        distribution_fps.append({
            KEY_G: a_gloss[KEY_G],
            KEY_TRAIN: [],
            KEY_VAL: [],
            KEY_TEST: [],
        })
        if show_dist:
            print(f"{a_gloss[KEY_G]}")
        for a_split in (KEY_TRAIN, KEY_VAL, KEY_TEST):
            for a_video in a_gloss[a_split]:
                video_data: cv2.VideoCapture= cv2.VideoCapture(f"{VIDEO_DIR /a_video[KEY_FILE]}")
                distribution_fps[-1][a_split].append(float(
                    video_data.get(cv2.CAP_PROP_FPS)
                ))
                video_data.release()
            if show_dist:
                avg: float= sum(distribution_fps[-1][a_split]) / len(distribution_fps[-1][a_split])
                print(f"    {a_split}")
                print(f"        {[int(el*1_000)/1_000 for el in distribution_fps[-1][a_split]]}")
                print(f"        average -> {avg} , median -> {median(sorted(distribution_fps[-1][a_split]))}")
        if show_dist:
            fps_list_on_gloss: list[float]= [el for el in distribution_fps[-1][KEY_TRAIN]]
            fps_list_on_gloss.extend([el for el in distribution_fps[-1][KEY_VAL]])
            fps_list_on_gloss.extend([el for el in distribution_fps[-1][KEY_TEST]])
            avg: float= sum(fps_list_on_gloss) / len(fps_list_on_gloss)
            print(f"    overall: average -> {avg} , median -> {median(sorted(distribution_fps[-1][a_split]))}")
            print()

    if show_dist:
        print('----------------------')
        print("---- FPS on split ----")
    all_fps_on_given_vids: list[float]= []
    for a_split in (KEY_TRAIN, KEY_VAL, KEY_TEST):
        fps_list_on_split: list[float]= []
        for a_gloss in distribution_fps:
            fps_list_on_split.extend(a_gloss[a_split])
            all_fps_on_given_vids.extend(a_gloss[a_split])
        if show_dist:
            avg: float= sum(fps_list_on_split) / len(fps_list_on_split)
            print(f"    {a_split}: average -> {avg} , median -> {median(sorted(fps_list_on_split))}")
    if show_dist:
        avg: float= sum(all_fps_on_given_vids) / len(all_fps_on_given_vids)
        print(f"    overall: average -> {avg} , median -> {median(sorted(all_fps_on_given_vids))}")
        print('---------------------------------------------------------')
        print('unique fps')
        unique_fps_list: list[float]= sorted( list(set(all_fps_on_given_vids)) )
        for an_fps_float in unique_fps_list:
            print(f"    {an_fps_float}")

    return median(sorted(all_fps_on_given_vids))


def get_median_quantity_imgs(annotations: list[dict], show_dist: bool=False) -> float:
    distribution_q_imgs: list[dict]= []

    for a_gloss in annotations:
        distribution_q_imgs.append({
            KEY_G: a_gloss[KEY_G],
            KEY_TRAIN: [],
            KEY_VAL: [],
            KEY_TEST: [],
        })
        if show_dist:
            print(f"{a_gloss[KEY_G]}")
        for a_split in (KEY_TRAIN, KEY_VAL, KEY_TEST):
            for a_video in a_gloss[a_split]:
                distribution_q_imgs[-1][a_split].append(len(a_video[KEY_LANDMARK]))
            if show_dist:
                avg: float= sum(distribution_q_imgs[-1][a_split]) / len(distribution_q_imgs[-1][a_split])
                print(f"    {a_split}: average -> {avg} , median -> {median(sorted(distribution_q_imgs[-1][a_split]))}")
        if show_dist:
            q_imgs_list_on_gloss: list[float]= [el for el in distribution_q_imgs[-1][KEY_TRAIN]]
            q_imgs_list_on_gloss.extend([el for el in distribution_q_imgs[-1][KEY_VAL]])
            q_imgs_list_on_gloss.extend([el for el in distribution_q_imgs[-1][KEY_TEST]])
            avg: float= sum(q_imgs_list_on_gloss) / len(q_imgs_list_on_gloss)
            print(f"    overall: average -> {avg} , median -> {median(sorted(distribution_q_imgs[-1][a_split]))}")
            print()

    if show_dist:
        print('----------------------')
        print("---- quantity images on split ----")
    all_q_imgs_on_given_vids: list[int]= []
    for a_split in (KEY_TRAIN, KEY_VAL, KEY_TEST):
        q_imgs_list_on_split: list[int]= []
        for a_gloss in distribution_q_imgs:
            q_imgs_list_on_split.extend(a_gloss[a_split])
            all_q_imgs_on_given_vids.extend(a_gloss[a_split])
        if show_dist:
            avg: float= sum(q_imgs_list_on_split) / len(q_imgs_list_on_split)
            print(f"    {a_split}: average -> {avg} , median -> {median(sorted(q_imgs_list_on_split))}")
    if show_dist:
        avg: float= sum(all_q_imgs_on_given_vids) / len(all_q_imgs_on_given_vids)
        print(f"    overall: average -> {avg} , median -> {median(sorted(all_q_imgs_on_given_vids))}")
        print('---------------------------------------------------------')
        print('unique quantity images')
        unique_q_imgs_list: list[int]= sorted( list(set(all_q_imgs_on_given_vids)) )
        for an_q_imgs in unique_q_imgs_list:
            print(f"    {an_q_imgs}")

    return median(sorted(all_q_imgs_on_given_vids))


def main() -> None:
    if do_all_files_exist(False):
        # create_video_annotations()
        # create_startend_video_annotations()
        # check_images_n_hands()
        # show_videos_fps_distribution()
        show_videos_quantity_imgs_distribution()
    else:
        do_all_files_exist(True)
if __name__=="__main__":
    main()
    '''
    took 1 hour and 3 minutes
    '''
