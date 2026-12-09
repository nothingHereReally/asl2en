from json import load as loadJson
from math import ceil
from pathlib import Path


PROJ_ROOT:     Path= Path(__file__).resolve().parent.parent.parent
LANDMARK_DIR:  Path= PROJ_ROOT /'dataset' /'hybrid_ds_asl_38' /'landmarks'
LANDMARK_PATH: Path= PROJ_ROOT /'dataset' /'hybrid_ds_asl_38' /'landmark.json'
LABELS_PATH:   Path= PROJ_ROOT /'model' /'labels.json'

EPOCHS:  int= 20
BATCH:   int= 16
KEY_G:   str= 'gloss'
KEY_GID: str= 'gloss_id'

KEY_TRAIN: str= 'train'
KEY_VAL:   str= 'val'
KEY_TEST:  str= 'test'
Q_TRAIN:   int= 8
Q_VAL:     int= 2
Q_TEST:    int= 5

KEY_PFOLDER:  str= 'parent_folder'
KEY_LANDMARK: str= 'landmark'

KEY_FILE:     str= 'file'
KEY_FACE:     str= 'face'
KEY_POSE:     str= 'pose'
KEY_LHAND:    str= 'left_hand'
KEY_RHAND:    str= 'right_hand'

Q_PERVID_NS_TRAIN: int= 18
Q_PERVID_NS_VAL:   int=  9
Q_PERVID_NS_TEST:  int= 18
QUANTITY_FRAME:       int= 25

WORTHY_FACE_IDX: tuple[int, ...]= (
    0, 2, 4, 10, 13, 14, 17, 33, 61, 64, 70, 93, 103,
    105, 107, 133, 145, 152, 159, 162, 168, 172, 195,
    263, 291, 294, 300, 323, 332, 334, 336, 362, 374,
    386, 389, 397
)
WORTHY_POSE_IDX: tuple[int, ...]= (11, 12, 13, 14, 15, 16, 23, 24)
Q_W_FACE: int= len(WORTHY_FACE_IDX)
Q_W_POSE: int= len(WORTHY_POSE_IDX)
Q_W_HAND: int= 21
LANDMARK_SHAPE: tuple[int, int]= (Q_W_FACE +Q_W_POSE +Q_W_HAND*2 +1, 2)

# -----------------------------
LM_IDX_TOP_LIP: int        =  0
LM_IDX_TIP_OF_FOREHEAD: int=  3
LM_IDX_RIGHT_MOST_EYE: int =  7
LM_IDX_RIGHT_MOST_LIP: int =  8
LM_IDX_CHIN_TIP: int       = 17
LM_IDX_RIGHT_EAR: int      = 19
LM_IDX_UP_TIP_NOSE: int    = 20
LM_IDX_LEFT_MOST_EYE: int  = 23
LM_IDX_LEFT_MOST_LIP: int  = 24
LM_IDX_LEFT_EAR: int       = 34
LMs_IDXs_FACE_GOOD: tuple= (
    LM_IDX_TOP_LIP,
    LM_IDX_TIP_OF_FOREHEAD,
    LM_IDX_RIGHT_MOST_EYE,
    LM_IDX_RIGHT_MOST_LIP,
    LM_IDX_CHIN_TIP,
    LM_IDX_RIGHT_EAR,
    LM_IDX_UP_TIP_NOSE,
    LM_IDX_LEFT_MOST_EYE,
    LM_IDX_LEFT_MOST_LIP,
    LM_IDX_LEFT_EAR,
)
# -----------------------------
# -- body rectangle
LM_IDX_LEFT_SHOULDER: int  = 36
LM_IDX_RIGHT_SHOULDER: int = 37
LM_IDX_LEFT_HIP: int       = 42
LM_IDX_RIGHT_HIP: int      = 43
# -----------------------------
# -- tip of arm
LM_IDX_LEFT_ARM_TIP:  int= 40
LM_IDX_RIGHT_ARM_TIP: int= 41
# -----------------------------
# -- index finger from hands
LM_IDX_LEFT_INDEXF_TIP: int= 52
LM_IDX_RIGHT_INDEXF_TIP:int= 73
# -----------------------------
LMs_IDXs_LEFT_H_NOT_INDEXF: tuple= (
    44, 45, 46, 47, 48,
    49, 50, 51,
    53, 54, 55, 56, 57,
    58, 59, 60, 61, 62,
    63, 64,
)
LMs_IDXs_RIGHT_H_NOT_INDEXF: tuple= (
    65, 66, 67, 68, 69,
    70, 71, 72,
    74, 75, 76, 77, 78,
    79, 80, 81, 82, 83,
    84, 85,
)


def load_dataset_annotations(trim_train: bool=True) -> list[dict]:
    with open(LANDMARK_PATH, 'r') as f:
        dataset_annotations: list= loadJson(f)
    for idx in range(len(dataset_annotations)):
        if trim_train:
            dataset_annotations[idx][KEY_TRAIN]= dataset_annotations[idx][KEY_TRAIN][:Q_TRAIN]
        assert len(dataset_annotations[idx][KEY_VAL]) == Q_VAL
        assert len(dataset_annotations[idx][KEY_TEST]) == Q_TEST

    return dataset_annotations


DS_ANNOTATIONS: list[dict]= load_dataset_annotations(trim_train=True)
STEPS_TRAIN: int= ceil(len(DS_ANNOTATIONS) *Q_PERVID_NS_TRAIN*Q_TRAIN / BATCH)
STEPS_VAL:   int= ceil(len(DS_ANNOTATIONS) *Q_PERVID_NS_VAL*Q_VAL     / BATCH)
LEN_GLOSS:   int= len(DS_ANNOTATIONS)


if __name__=='__main__':
    no_problem: bool= True
    for a_gloss in DS_ANNOTATIONS:
        for a_split, min_q in zip(
            (KEY_TRAIN, KEY_VAL, KEY_TEST),
            (Q_TRAIN,   Q_VAL,   Q_TEST),
        ):
            q_vids: int= len(a_gloss[a_split])
            assert min_q <= q_vids, f"prob( {a_split} ): should be {min_q} <= {q_vids}"
            for a_video in a_gloss[a_split]:
                for an_img in a_video[KEY_LANDMARK]:
                    if not (LANDMARK_DIR /a_video[KEY_PFOLDER] /an_img[KEY_FILE]).exists():
                        print(f"prob: file not exist {a_video[KEY_PFOLDER]} -> {an_img[KEY_FILE]}")
                        no_problem= False
    if no_problem:
        print('all good, all files exists')
    else:
        print('has file not exist, as said above')
