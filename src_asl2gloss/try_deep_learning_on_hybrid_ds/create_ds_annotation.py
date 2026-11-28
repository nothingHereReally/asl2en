import cv2
import numpy as np

from mediapipe.python.solutions.holistic import Holistic
from pathlib import Path
from typing import Any




PROJ_ROOT: Path   = Path(__file__).parent.parent.parent
DATASET_DIR: Path = PROJ_ROOT /"dataset" /"hybrid_ds_asl_38"
VIDEO_DIR: Path   = DATASET_DIR /"videos"
LANDMARK_DIR: Path= DATASET_DIR /"landmarks"
SKELETON_DIR: Path= DATASET_DIR /"skeletons"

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
            {KEY_FILE: "69241.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "68011.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "68208.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "70212.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "70266.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "67424.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "07075.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "07076.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_VAL: [
            {KEY_FILE: "07069.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "07071.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_TEST: [
            {KEY_FILE: "65225.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "68012.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "07068.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "07097.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "07099.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
    },
    {
        KEY_G: 'drink',
        KEY_TRAIN: [
            {KEY_FILE: "70173.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "68042.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "68041.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "17725.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "17726.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "17729.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "17731.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "17730.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "17732.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "17711.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "17714.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "17715.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "17717.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "17719.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "17709.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "67594.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_VAL: [
            {KEY_FILE: "17712.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "17734.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_TEST: [
            {KEY_FILE: "17710.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "69302.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "68538.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "68660.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "17727.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
    },
    {
        KEY_G: 'computer',
        KEY_TRAIN: [
            {KEY_FILE: "12314.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "12318.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "81241.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "81242.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "12331.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "12336.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "69054.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "68028.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_VAL: [
            {KEY_FILE: "81234.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "81235.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_TEST: [
            {KEY_FILE: "12306.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "12326.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "12321.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "12322.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "12312.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
    },
    {
        KEY_G: 'before',
        KEY_TRAIN: [
            {KEY_FILE: "05744.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "05747.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "81243.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "81244.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "81245.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "05750.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "05748.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "05727.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_VAL: [
            {KEY_FILE: "05729.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "65167.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_TEST: [
            {KEY_FILE: "05730.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "05739.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "05740.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "05733.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "05736.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
    },
    {
        KEY_G: 'chair',
        KEY_TRAIN: [
            {KEY_FILE: "09850.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "09851.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "09856.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "65328.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "67483.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "68019.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "68580.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "70230.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "70263.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "09857.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "09858.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "09859.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "09860.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "09861.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "09862.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "09863.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "09865.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "09866.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "09867.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_VAL: [
            {KEY_FILE: "09854.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "09849.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_TEST: [
            {KEY_FILE: "09848.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "09855.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "09847.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "09869.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "09853.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
    },
    {
        KEY_G: 'go',
        KEY_TRAIN: [
            {KEY_FILE: "24969.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "24970.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "24857.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "24954.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "24955.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "24956.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "24947.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "24941.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "24973.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "24943.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "24971.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "24965.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "68292.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_VAL: [
            {KEY_FILE: "24948.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "24951.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_TEST: [
            {KEY_FILE: "24940.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "24946.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "65824.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "67715.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "69345.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
    },
    {
        KEY_G: 'clothes',
        KEY_TRAIN: [
            {KEY_FILE: "11314.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "11315.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "11316.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "11311.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "68024.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "68870.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "11327.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "11328.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "11329.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "11317.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "11318.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "11319.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "11320.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "11322.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "11323.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "11324.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "11325.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "11326.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_VAL: [
            {KEY_FILE: "11305.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "11313.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_TEST: [
            {KEY_FILE: "11330.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "11312.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "11310.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "11309.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "11321.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
    },
    {
        KEY_G: 'who',
        KEY_TRAIN: [
            {KEY_FILE: "63239.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "63227.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "63231.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "63241.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "66778.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "66779.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "67066.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "68183.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "68890.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_VAL: [
            {KEY_FILE: "63238.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "69534.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_TEST: [
            {KEY_FILE: "63219.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "63233.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "63226.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "63225.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "63230.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
    },
    {
        KEY_G: 'candy',
        KEY_TRAIN: [
            {KEY_FILE: "08919.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "08921.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "08928.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "65299.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "68018.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "67468.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "68790.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "70326.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_VAL: [
            {KEY_FILE: "08926.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "08927.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_TEST: [
            {KEY_FILE: "08925.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "08929.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "08923.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "08916.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "08915.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
    },
    {
        KEY_G: 'cousin',
        KEY_TRAIN: [
            {KEY_FILE: "13640.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "13641.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "13642.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "13631.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "13632.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "13647.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "13648.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "13646.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "13634.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "13635.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "13636.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "68592.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "70332.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "13637.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "13638.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "13639.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_VAL: [
            {KEY_FILE: "13644.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "13645.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_TEST: [
            {KEY_FILE: "13643.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "13630.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "13633.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "65415.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "67535.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
    },
    {
        KEY_G: 'mine_my',
        KEY_TRAIN: [
            {KEY_FILE: "37471.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "36140.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "37472.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "36141.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "37476.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "36145.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "37469.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "36139.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "37475.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "37474.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "67920.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "69404.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_VAL: [
            {KEY_FILE: "37477.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "36146.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_TEST: [
            {KEY_FILE: "36144.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "37464.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "37473.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "36142.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "37470.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
    },
    {
        KEY_G: 'me',
        KEY_TRAIN: [
            {KEY_FILE: "35545.mp4",                   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "67879.mp4",                   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "6411588958209695-ME.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "22192344699736766-ME.mp4",    KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "6421087005073287-ME.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "5691724461344478-ME.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "7378759651365803-ME.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "4545746926162382-ME.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "6366246076484883-ME.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "8334054758517455-ME.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "5706413352425115-ME.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "2576140497310784-ME.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "7227128162421703-ME.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "0035172227152260316-ME.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "6882259554153813-seedME.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_VAL: [
            {KEY_FILE: "35267.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "35548.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_TEST: [
            {KEY_FILE: "35546.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "35547.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "35550.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "35544.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "35549.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
    },
    {
        KEY_G: 'stomach',
        KEY_TRAIN: [
            {KEY_FILE: "54884.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "81247.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "54881.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "54879.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "66560.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "67248.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "81246.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "81248.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_VAL: [
            {KEY_FILE: "54878.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "54885.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_TEST: [
            {KEY_FILE: "54870.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "54882.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "54883.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "54886.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "54880.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
    },
    {
        KEY_G: 'have',
        KEY_TRAIN: [
            {KEY_FILE: "26757.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "26773.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "26779.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "26770.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "26768.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "26778.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "26767.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "26766.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "26776.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "70221.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_VAL: [
            {KEY_FILE: "26775.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "26777.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_TEST: [
            {KEY_FILE: "68069.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "67746.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "69088.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "68984.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "69360.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
    },
    {
        KEY_G: 'need',
        KEY_TRAIN: [
            {KEY_FILE: "37887.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "37888.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "37889.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "37890.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "37891.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "37879.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "37886.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "37894.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "37892.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "37893.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "67925.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_VAL: [
            {KEY_FILE: "37884.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "37885.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_TEST: [
            {KEY_FILE: "37881.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "37883.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "37882.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "68544.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "70237.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
    },
    {
        KEY_G: 'see',
        KEY_TRAIN: [
            {KEY_FILE: "50107.mp4",                KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "50125.mp4",                KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "50122.mp4",                KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "50127.mp4",                KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "69460.mp4",                KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "4342737241901915-SEE.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "6126331658791906-SEE.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "682277049268821-SEE.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "9386805628062223-SEE.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_VAL: [
            {KEY_FILE: "68444.mp4",                KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "2739015087815422-SEE.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_TEST: [
            {KEY_FILE: "50128.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "50123.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "50120.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "50126.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "67178.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
    },
    {
        KEY_G: 'feel',
        KEY_TRAIN: [
            {KEY_FILE: "21438.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "21439.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "21440.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "21425.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "21434.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "21442.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "21441.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "65696.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_VAL: [
            {KEY_FILE: "21432.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "21436.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_TEST: [
            {KEY_FILE: "21435.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "21433.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "21437.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "67653.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "69319.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
    },
    {
        KEY_G: 'hurt',
        KEY_TRAIN: [
            {KEY_FILE: "28453.mp4",                   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "28440.mp4",                   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "28441.mp4",                   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "28450.mp4",                   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "70147.mp4",                   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "16631130373956604-HURT.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "9086920406108443-HURT.mp4",   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "5570536346951789-HURT.mp4",   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "012220954143284501-HURT.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "2609737790861999-HURT.mp4",   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "39916997099175644-HURT.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_VAL: [
            {KEY_FILE: "28443.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "28444.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_TEST: [
            {KEY_FILE: "28452.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "28438.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "28445.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "28446.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "28454.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
    },
    {
        KEY_G: 'fever',
        KEY_TRAIN: [
            {KEY_FILE: "78221.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "78222.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "78223.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "78224.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "78225.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "81253.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "81254.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "81255.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_VAL: [
            {KEY_FILE: "78219.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "78220.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_TEST: [
            {KEY_FILE: "78226.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "81249.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "81252.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "81250.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "81251.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
    },
    {
        KEY_G: 'dizzy',
        KEY_TRAIN: [
            {KEY_FILE: "16980.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "16988.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "16982.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "78228.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "78229.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "81257.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "81258.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "81259.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "81260.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_VAL: [
            {KEY_FILE: "16986.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "16985.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_TEST: [
            {KEY_FILE: "16987.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "16984.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "65501.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "78227.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "81256.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
    },
    {
        KEY_G: 'headache',
        KEY_TRAIN: [
            {KEY_FILE: "26841.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "26842.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "26843.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "26844.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "26846.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "26838.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "26834.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "26845.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "26835.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "26836.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_VAL: [
            {KEY_FILE: "65881.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "67747.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_TEST: [
            {KEY_FILE: "26832.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "26839.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "26840.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "26837.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "26833.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
    },
    {
        KEY_G: 'doctor',
        KEY_TRAIN: [
            {KEY_FILE: "17022.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "17023.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "67579.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "68842.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "70049.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "17017.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "17016.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "17024.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "17025.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "65503.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "65504.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "17018.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_VAL: [
            {KEY_FILE: "17014.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "17015.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_TEST: [
            {KEY_FILE: "17007.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "17020.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "17019.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "17013.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "17026.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
    },
    {
        KEY_G: 'body',
        KEY_TRAIN: [
            {KEY_FILE: "23152470677862436-BODY.mp4",    KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "14988750046183918-BODY.mp4",    KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "22658344717761292-BODY.mp4",    KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "5487980874423544-BODY.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "6459896690781501-BODY.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "3219216092683568-BODY.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "7381642274284421-BODY.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "3003852815347694-seedBODY.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_VAL: [
            {KEY_FILE: "38673461744862414-BODY.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "31812874442193184-BODY.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_TEST: [
            {KEY_FILE: "18110186267814066-BODY.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "7111482896558119-BODY.mp4",   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "012509162398409268-BODY.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "023036288555289275-BODY.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "18235319744310297-BODY.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
    },
    {
        KEY_G: 'ear',
        KEY_TRAIN: [
            {KEY_FILE: "6904017055031177-EAR.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "06251353179823571-EAR.mp4",    KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "3550234595479076-EAR.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "23747369865179402-EAR.mp4",    KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "004887131733942285-EAR.mp4",   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "015143605161060059-EAR.mp4",   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "393295857925948-EAR.mp4",      KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "3597923622170567-EAR.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "4496497579994534-EAR.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "156747591554246-EAR.mp4",      KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "24470512221089535-EAR.mp4",    KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "1856278575298309-seedEAR.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "1677354883522144-EAR.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_VAL: [
            {KEY_FILE: "4402580501014326-EAR.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "48472331371206123-EAR.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_TEST: [
            {KEY_FILE: "7453873486095204-EAR.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "22124278737999714-EAR.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "4886596064274962-EAR.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "4980479911230302-EAR.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "468644667228318-EAR.mp4",   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
    },
    {
        KEY_G: 'eyes',
        KEY_TRAIN: [
            {KEY_FILE: "4799020574000763-EYES.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "1417646504520429-EYES.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "06163237568266666-EYES.mp4",    KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "0259965808147955-EYES.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "32332228660933526-EYES.mp4",    KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "32695601160288645-EYES.mp4",    KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "0825936687116755-EYES.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "015907943367508448-EYES.mp4",   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "32913239320491705-EYES.mp4",    KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "11765090581788384-EYES.mp4",    KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "024859836566530236-EYES.mp4",   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "2960811103126946-EYES.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "1710485018536383-seedEYES.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_VAL: [
            {KEY_FILE: "4798839631383074-EYES.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "18542508287605441-EYES.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_TEST: [
            {KEY_FILE: "09936405951023719-EYES.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "23137361727286043-EYES.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "3703962814561417-EYES.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "31593048576495075-EYES.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "4324249049090094-EYES.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
    },
    {
        KEY_G: 'head',
        KEY_TRAIN: [
            {KEY_FILE: "04384724186611-HEAD.mp4",    KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "209949774531083-HEAD.mp4",   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "14486467848103057-HEAD.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "3011506857442785-HEAD.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "7216744097791985-HEAD.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "6723633822967117-HEAD.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "24680684027267863-HEAD.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "49019167048619505-HEAD.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "09712564478415864-HEAD.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "2820341113576026-HEAD.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "24673566947760395-HEAD.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "1434058469566546-HEAD.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_VAL: [
            {KEY_FILE: "6435251723193283-HEAD.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "6931138867364373-HEAD.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_TEST: [
            {KEY_FILE: "22456983792819685-HEAD.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "5670994066372224-HEAD.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "42134820560428166-HEAD.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "708769017680714-HEAD.mp4",   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "18306126220160568-HEAD.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
    },
    {
        KEY_G: 'nose',
        KEY_TRAIN: [
            {KEY_FILE: "08859205707077078-NOSE.mp4",    KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "6032656220146979-NOSE.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "11213721786275399-NOSE.mp4",    KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "2691787200603868-NOSE.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "37138484525407467-NOSE.mp4",    KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "12789189992227112-NOSE.mp4",    KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "09217547618470956-NOSE.mp4",    KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "33334259968320534-NOSE.mp4",    KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "27103930782829466-NOSE.mp4",    KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "024011464372713398-NOSE.mp4",   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "6657895793756088-NOSE.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "6746586649060085-NOSE.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "3712619010031373-seedNOSE.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_VAL: [
            {KEY_FILE: "27763818780548877-NOSE.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "2649632981009986-NOSE.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_TEST: [
            {KEY_FILE: "6652814499755777-NOSE.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "388468441362549-NOSE.mp4",   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "388068410054895-NOSE.mp4",   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "05530025137611427-NOSE.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "11100447586620077-NOSE.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
    },
    {
        KEY_G: 'chin',
        KEY_TRAIN: [
            {KEY_FILE: "45798047890015803-CHIN 2.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "11642380273775732-CHIN 2.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "5804474557706663-CHIN 2.mp4",   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "45079112918929276-CHIN 2.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "7489397758558725-CHIN 2.mp4",   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "6126017782493465-CHIN 2.mp4",   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "25405637892250943-CHIN 2.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "3969659858373005-CHIN 2.mp4",   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "17378200161913648-CHIN 2.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "30852673069728254-CHIN 2.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "028431370391587052-CHIN 2.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "41965703854599123-CHIN 2.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_VAL: [
            {KEY_FILE: "1921109044689493-CHIN 2.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "3145184748224372-CHIN 2.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_TEST: [
            {KEY_FILE: "09176723865512693-CHIN 2.mp4",    KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "22956006243428684-CHIN 2.mp4",    KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "6388058030166044-CHIN 2.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "09101309522440815-CHIN 2.mp4",    KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "7475699875205186-seedCHIN 2.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
    },
    {
        KEY_G: 'gum',
        KEY_TRAIN: [
            {KEY_FILE: "07050828584534741-GUM.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "6525706206661304-GUM.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "15670060196174318-GUM.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "7959535258775348-GUM.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "6083769831208186-GUM.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "41310640938491505-GUM.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "49233665334372345-GUM.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "6833405506171966-GUM.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "07804494694411823-GUM.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "6458203226414239-GUM.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "7567845252066006-GUM.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "17151697988510128-GUM.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "7553281453781038-GUM.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_VAL: [
            {KEY_FILE: "0663439230334546-GUM.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "7307539259823796-GUM.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_TEST: [
            {KEY_FILE: "018213254785876654-GUM.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "3704551309457076-GUM.mp4",   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "8098218886424609-GUM.mp4",   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "5169364593751733-GUM.mp4",   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "6774779032894782-GUM.mp4",   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
    },
    {
        KEY_G: 'mouth',
        KEY_TRAIN: [
            {KEY_FILE: "5193451899614112-MOUTH.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "17189033119247688-MOUTH.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "11034432898849245-MOUTH.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "36938644349320904-MOUTH.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "07770960749445921-MOUTH.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "27934471953770945-MOUTH.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "03816967766642465-MOUTH.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "38571484397842015-MOUTH.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "08629381582280149-MOUTH.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "36090957279237323-MOUTH.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "38196977602640914-MOUTH.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_VAL: [
            {KEY_FILE: "3755885673667929-MOUTH.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "16288519431904458-MOUTH.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_TEST: [
            {KEY_FILE: "3108143937298642-MOUTH.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "43438530362822236-MOUTH.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "5432467311144609-MOUTH.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "5022024196847912-MOUTH.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "5548976355283721-MOUTH.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
    },
    {
        KEY_G: 'neck',
        KEY_TRAIN: [
            {KEY_FILE: "40869836172089014-NECK.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "392847143355763-NECK.mp4",   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "04541132470344267-NECK.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "7132418799120459-NECK.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "2914346788925697-NECK.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "2117672377435793-NECK.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "1105210028899144-NECK.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "10197900855285669-NECK.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "11253959737739772-NECK.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_VAL: [
            {KEY_FILE: "5912486425716992-NECK.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "6444945863834219-NECK.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_TEST: [
            {KEY_FILE: "7432560177781751-NECK.mp4",   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "010111338865819608-NECK.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "029915112474971917-NECK.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "002159742772197104-NECK.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "46050718150682335-NECK.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
    },
    {
        KEY_G: 'tongue',
        KEY_TRAIN: [
            {KEY_FILE: "16538366877078858-TONGUE.mp4",    KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "2928599376925225-TONGUE.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "4578141062450063-TONGUE.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "1731074372958592-TONGUE.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "5322853783203081-TONGUE.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "3766203415307263-TONGUE.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "44185907261489477-TONGUE.mp4",    KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "29312176513514654-TONGUE.mp4",    KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "43750843655956917-TONGUE.mp4",    KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "18793572427530347-TONGUE.mp4",    KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "4716794408227516-TONGUE.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "5231084233910046-seedTONGUE.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_VAL: [
            {KEY_FILE: "7378948905149243-TONGUE.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "5125705967911591-TONGUE.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_TEST: [
            {KEY_FILE: "25040182027203084-TONGUE.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "2995978175034413-TONGUE.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "11388872998746447-TONGUE.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "10952554539506631-TONGUE.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "3180818311436544-TONGUE.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
    },
    {
        KEY_G: 'arm',
        KEY_TRAIN: [
            {KEY_FILE: "3280914345213024-ARM 3.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "1703736894296095-ARM 3.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "1766551266387144-ARM 3.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "44775996014584885-ARM 3.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "46904377801196495-ARM 3.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "18436257304546988-ARM 3.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "06875405886440444-ARM 3.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "40026841881315-ARM 3.mp4",    KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "18252662803841702-ARM 3.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "3532171049708259-ARM 3.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "6451133306899228-ARM 3.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "1535086938572987-ARM 3.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "252084110246515-ARM 3.mp4",   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_VAL: [
            {KEY_FILE: "46398054082560547-ARM 3.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "13014078898215797-ARM 3.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_TEST: [
            {KEY_FILE: "6252908560318753-ARM 3.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "20151143656361903-ARM 3.mp4",    KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "38957968308015767-ARM 3.mp4",    KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "3875903439603874-ARM 3.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "5617325649329079-seedARM 3.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
    },
    {
        KEY_G: 'finger',
        KEY_TRAIN: [
            {KEY_FILE: "33057973168830923-FINGER.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "2196507384016626-FINGER.mp4",   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "47727751077906433-FINGER.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "30123812533804895-FINGER.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "19511824774736541-FINGER.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "006007887322393879-FINGER.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "3237225336922218-FINGER.mp4",   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "3017633228385066-FINGER.mp4",   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "6325675928394079-FINGER.mp4",   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "6537381381903058-FINGER.mp4",   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_VAL: [
            {KEY_FILE: "3781013762752725-FINGER.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "3825663392118379-FINGER.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_TEST: [
            {KEY_FILE: "4033702656472984-FINGER.mp4",      KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "42851478328968695-FINGER.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "35791960976845894-FINGER.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "06889282709145239-FINGER.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "31835717268957353-seedFINGER.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
    },
    {
        KEY_G: 'hands',
        KEY_TRAIN: [
            {KEY_FILE: "09820261529418906-HANDS.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "6719352826133227-HANDS.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "6368495873121254-HANDS.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "24253465795861295-HANDS.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "04268194927860791-HANDS.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "8187487299677705-HANDS.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "7720364098262635-HANDS.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "41033415539817586-HANDS.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_VAL: [
            {KEY_FILE: "31487135960578416-HANDS.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "3802234939313722-HANDS.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_TEST: [
            {KEY_FILE: "4141697998179248-HANDS.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "5315418020402818-HANDS.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "5548063463829158-HANDS.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "13923543055899334-HANDS.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "6720783140394533-HANDS.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
    },
    {
        KEY_G: 'heart',
        KEY_TRAIN: [
            {KEY_FILE: "6466497454416145-HEARTBODY.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "5710813665222216-HEARTBODY.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "561963088245941-HEARTBODY.mp4",   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "5977460365096976-HEARTBODY.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "2898262557497693-HEARTBODY.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "4070974316820264-HEARTBODY.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "6597977577129788-HEARTBODY.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "14629201741355402-HEARTBODY.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "20132491671886066-HEARTBODY.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "5754764115128781-HEARTBODY.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "23476630068245297-HEARTBODY.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "5145420536026162-HEARTBODY.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "47938919974598626-HEARTBODY.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_VAL: [
            {KEY_FILE: "21189655894981962-HEARTBODY.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "5885245957009604-HEARTBODY.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_TEST: [
            {KEY_FILE: "5396509619343579-HEARTBODY.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "32138134663150675-HEARTBODY.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "06823095187885575-HEARTBODY.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "20146972673867425-HEARTBODY.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "0596738632892615-HEARTBODY.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
    },
    {
        KEY_G: 'lungs',
        KEY_TRAIN: [
            {KEY_FILE: "5830051383767008-LUNGS.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "982114265618838-LUNGS.mp4",   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "07014496526883707-LUNGS.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "25611976222926836-LUNGS.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "2960784973349957-LUNGS.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "5915817261595504-LUNGS.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "5064445532351614-LUNGS.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "5351840003920145-LUNGS.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_VAL: [
            {KEY_FILE: "5647565128465428-LUNGS.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "17927180292408784-LUNGS.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_TEST: [
            {KEY_FILE: "5897532389009943-LUNGS.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "3156394499603383-LUNGS.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "5847004858651264-LUNGS.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "03926378975519795-LUNGS.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "1361388675596844-LUNGS.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
    },
    {
        KEY_G: 'shoulder',
        KEY_TRAIN: [
            {KEY_FILE: "5030770445869783-SHOULDER.mp4",    KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "0015823648451052108-SHOULDER.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "5375547392845288-SHOULDER.mp4",    KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "620816222847451-SHOULDER.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "33812397275866224-SHOULDER.mp4",   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "6101256568316258-SHOULDER.mp4",    KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "6045076691946099-SHOULDER.mp4",    KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "286056050097667-SHOULDER.mp4",     KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "1674492320377452-SHOULDER.mp4",    KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "10026272000810366-SHOULDER.mp4",   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_VAL: [
            {KEY_FILE: "33477858047544085-SHOULDER.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "564853635851184-SHOULDER.mp4",   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
        KEY_TEST: [
            {KEY_FILE: "08082334261631097-SHOULDER.mp4", KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "0752008538127451-SHOULDER.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "5688080856457567-SHOULDER.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "5366284286897927-SHOULDER.mp4",  KEY_IMGSTART: -1, KEY_IMGEND: -1,},
            {KEY_FILE: "372842197823239-SHOULDER.mp4",   KEY_IMGSTART: -1, KEY_IMGEND: -1,},
        ],
    }
]


def do_all_files_exist(show_msg: bool) -> bool:
    err_msg: list[str]= []

    for a_gloss in GLOSS_VIDEOS_LIST:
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


def main() -> None:
    do_all_files_exist(True)
if __name__=="__main__":
    main()
