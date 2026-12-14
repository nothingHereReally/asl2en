from json import load as loadJson
from math import ceil, floor
from pathlib import Path
from typing import Any
from keras import ops
from keras.layers import Dense, Layer, LayerNormalization, MultiHeadAttention
from keras.saving import load_model, register_keras_serializable
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

import cv2
import numpy as np




PROJ_ROOT: Path= Path(__file__).parent.parent.parent
LANDMARK_DIR: Path= PROJ_ROOT /'dataset' /'hybrid_ds_asl_38' /'landmarks'
LANDMARK_PATH: Path= PROJ_ROOT /'dataset' /'hybrid_ds_asl_38' /'landmark.json'
DS_ANNOTATION_PATH: Path= PROJ_ROOT /'dataset' /'hybrid_ds_asl_38' /'landmark.json'
MODEL_PATH: Path= PROJ_ROOT /'model' /'hybrid_ds_v85_151k_params' /'aslvid2gloss_v85.keras'
LABEL_PATH: Path= PROJ_ROOT /'model' /'hybrid_ds_v85_151k_params' /'labels.json'
STATS_PATH: Path= PROJ_ROOT /'model' /'hybrid_ds_v85_151k_params' /'ml_stats_image'

KEY_G:        str= 'gloss'
KEY_GID:      str= 'gloss_id'
KEY_VIDS:     str= 'videos'
KEY_LANDMARK: str= 'landmark'
KEY_PFOLDER:  str= 'parent_folder'
KEY_FILE:     str= 'file'
KEY_FACE:     str= 'face'
KEY_POSE:     str= 'pose'
KEY_LHAND:    str= 'left_hand'
KEY_RHAND:    str= 'right_hand'
BATCH:        int= 32

KEY_TRAIN:         str= 'train'
KEY_VAL:           str= 'val'
KEY_TEST:          str= 'test'
Q_TRAIN:           int= 8
Q_VAL:             int= 2
Q_TEST:            int= 5
Q_PERVID_NS_TRAIN: int= 18
Q_PERVID_NS_VAL:   int=  9
Q_PERVID_NS_TEST:  int= 18
QUANTITY_FRAME:    int= 25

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


# -- for custom layers needed by model -- start -----------
@register_keras_serializable()
class EncoderTransformer( Layer ):
    def __init__(
        self,
        num_heads: int=4,  # 8 on 'attention is all u need' (2017)
        key_dim: int=43,   # 64 on 'attention is all u need' (2017)
        value_dim: int=43, # --> so that 43*4= 172= 86*2
        dropout: float=0.1,
        ann_units: int=2048,
        name: str='encoder_transformer',
        **kwargs
    ):
        super().__init__(**kwargs)
        self.num_heads= num_heads
        self.key_dim=   key_dim
        self.value_dim= value_dim
        self.dropout=   dropout
        self.ann_units= ann_units
        self.name=      name
    def build(self, input_shape):
        # assert len(input_shape)==3
        d_model= input_shape[-1]
        self.multiHeadAtt= MultiHeadAttention(
            num_heads=self.num_heads,
            key_dim=self.key_dim,
            value_dim=self.value_dim,
            dropout=self.dropout,
            use_bias=True,
        )
        self.normAfterMHA= LayerNormalization()
        self.ann= Dense(
            units=self.ann_units,
            activation='relu'
        )
        self.annBringBackShape= Dense(
            units=d_model,
            activation='relu'
        )
        self.normAfterAnn= LayerNormalization()
    def call(self, data_input):
        data= self.multiHeadAtt(
            query=data_input,
            value=data_input,
            key=data_input,
        )
        data= ops.add(data, data_input)
        data_after_mha= self.normAfterMHA(data)

        data= self.ann(data_after_mha)
        data= self.annBringBackShape(data)
        data= ops.add(data, data_after_mha)
        data= self.normAfterAnn(data)

        return data
    def get_config(self):
        return {
            **super().get_config(),
            "num_heads": self.num_heads,
            "key_dim":   self.key_dim,
            "value_dim": self.value_dim,
            "dropout":   self.dropout,
            "ann_units": self.ann_units,
            "name":      self.name,
        }
@register_keras_serializable()
class NTimesEncoderTransformer(Layer):
    def __init__(
        self,
        n_times: int=6,
        num_heads: int=4,  # 8 on 'attention is all u need' (2017)
        key_dim: int=43,   # 64 on 'attention is all u need' (2017)
        value_dim: int=43, # --> so that 43*4= 172= 86*2
        dropout: float=0.1,
        ann_units: int=2048,
        name: str='multi_encoder_in_sequence',
        **kwargs
    ):
        super().__init__(**kwargs)
        self.n_times=   n_times
        self.num_heads= num_heads
        self.key_dim=   key_dim
        self.value_dim= value_dim
        self.dropout=   dropout
        self.ann_units= ann_units
        self.name=      name
    def build(self, input_shape):
        # assert len(input_shape)==3
        del input_shape
        self.encoder_seq= [EncoderTransformer(
            num_heads=self.num_heads,
            key_dim=self.key_dim,
            value_dim=self.value_dim,
            dropout=self.dropout,
            ann_units=self.ann_units,
            name=f"enc_{idx}",
        ) for idx in range(self.n_times)]
    def call(self, data_input):
        data= data_input
        for encoder in self.encoder_seq:
            data= encoder(data)
        return data
    def get_config(self):
        return {
            **super().get_config(),
            "n_times":   self.n_times,
            "num_heads": self.num_heads,
            "key_dim":   self.key_dim,
            "value_dim": self.value_dim,
            "dropout":   self.dropout,
            "ann_units": self.ann_units,
            "name":      self.name,
        }
@register_keras_serializable()
class AttentionPooling(Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def build(self, input_shape):
        self.scoring_layer= Dense(1, activation="tanh")
        del input_shape
    def call(self, inputs):
        # -- inputs shape (B, T, D)
        scores= self.scoring_layer(inputs) # be shape (B, T, 1)
        weights= ops.softmax(scores, axis=1) # norm via softmax still shape (B, T, 1)
        # weights, accross what time is it most important
        # ie. among on T from (B, T, D) where do we need
        # -- to pay attention to 1st, 2nd, ...
        return ops.sum(inputs * weights, axis=1) # shape (B, D)
@register_keras_serializable()
class ExtractFeatures(Layer):
    def __init__(self, name: str='extract_features', **kwargs):
        super().__init__(**kwargs)
        self.name= name
    def build(self, input_shape):
        del input_shape
    def _get2dots_frombody(self, landmarks):
        '''
        input -- shape of (..., be >= 86, 2)
        -------------------------------
        returned shape is (...,  2, 2)
        '''
        shoulder_center= (
            landmarks[..., LM_IDX_LEFT_SHOULDER:LM_IDX_LEFT_SHOULDER+1, :] +
            landmarks[..., LM_IDX_RIGHT_SHOULDER:LM_IDX_RIGHT_SHOULDER+1, :]
        )/2.0
        hip_center= (
            landmarks[..., LM_IDX_LEFT_HIP:LM_IDX_LEFT_HIP+1, :] +
            landmarks[..., LM_IDX_RIGHT_HIP:LM_IDX_RIGHT_HIP+1, :]
        )/2.0
        shoulder_hip_center= (shoulder_center +hip_center)/2.0
        '''
        shoulder_center and hip_center, both has shape (..., 1, 2)
        so as shoulder_hip_center has shape (..., 1, 2)
        '''
        return ops.concatenate([
            (shoulder_center+shoulder_hip_center)/2.0,
            (shoulder_hip_center+hip_center)/2.0,
        ], axis=-2)
    def call(self, input):
        left_indexf_tip: Any= input[..., LM_IDX_LEFT_INDEXF_TIP:LM_IDX_LEFT_INDEXF_TIP+1, :]
        right_indexf_tip: Any= input[..., LM_IDX_RIGHT_INDEXF_TIP:LM_IDX_RIGHT_INDEXF_TIP+1, :]
        the_rest: Any= ops.concatenate(
            [
                ops.take(input, indices=LMs_IDXs_FACE_GOOD, axis=-2),
                self._get2dots_frombody(input),
                input[..., Q_W_FACE:Q_W_FACE+Q_W_POSE, :],
                ops.take(input, indices=LMs_IDXs_LEFT_H_NOT_INDEXF, axis=-2),
                ops.take(input, indices=LMs_IDXs_RIGHT_H_NOT_INDEXF, axis=-2),
            ],
            axis=-2,
        )
        '''
        left_indexf_tip  shape (B, QUANTITY_FRAME, 1, 2)
        right_indexf_tip shape (B, QUANTITY_FRAME, 1, 2)
        the_rest of shape (B, QUANTITY_FRAME, 10 +2 +8 +20 +20, 2) --> (B, QF, 60, 2)
        '''
        left_indexf_tip= (the_rest - left_indexf_tip)**2
        right_indexf_tip= (the_rest - right_indexf_tip)**2
        left_indexf_tip= ops.sqrt(ops.sum(left_indexf_tip, axis=-1, keepdims=False))
        right_indexf_tip= ops.sqrt(ops.sum(right_indexf_tip, axis=-1, keepdims=False))
        '''
        left_indexf_tip  shape (B, QUANTITY_FRAME, 60)
        right_indexf_tip shape (B, QUANTITY_FRAME, 60)
        '''
        left_indexf_tip=  left_indexf_tip  * input[..., -1:, 0]
        right_indexf_tip= right_indexf_tip * input[..., -1:, 1]

        return ops.concatenate([
            left_indexf_tip,
            right_indexf_tip,
        ], axis=-1)
    def get_config(self):
        return {
            **super().get_config(),
            "name":      self.name,
        }
# -- for custom layers needed by model -- end -------------
def has_atleast1hand(annotation: dict) -> bool:
    return bool(annotation[KEY_FACE] and annotation[KEY_POSE] and
                (annotation[KEY_LHAND] or annotation[KEY_RHAND]))
def load_dataset_annotations(trim_train: bool=True) -> list[dict]:
    with open(LANDMARK_PATH, 'r') as f:
        dataset_annotations: list= loadJson(f)
    for idx in range(len(dataset_annotations)):
        if trim_train:
            dataset_annotations[idx][KEY_TRAIN]= dataset_annotations[idx][KEY_TRAIN][:Q_TRAIN]
        assert len(dataset_annotations[idx][KEY_VAL]) == Q_VAL
        assert len(dataset_annotations[idx][KEY_TEST]) == Q_TEST

    return dataset_annotations


def save_stats(
    split: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str],
    untill: int,
    create_files: bool=False,
) -> None:
    class_ids: list[int]= list(range(len(labels)))
    scores: dict[str, float]= {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(
            y_true, y_pred, labels=class_ids[:untill], average='macro',
        ),
        'recall': recall_score(
            y_true, y_pred, labels=class_ids[:untill], average='macro',
        ),
        'f1_score': f1_score(
            y_true, y_pred, labels=class_ids[:untill], average='macro',
        ),
    }
    if not STATS_PATH.exists() and create_files:
        STATS_PATH.mkdir()

    print(f"\n-------------------------")
    print(f"---- {split} ----")
    for metric, score in scores.items():
        # if create_files:
        #     image= np.full((120, 520, 3), 255, dtype=np.uint8)
        #     cv2.putText(image, f"{split.capitalize()} {metric.replace('_', '-')}:",
        #                 (20, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (35, 35, 35), 2)
        #     cv2.putText(image, f"{score * 100:.2f}%", (20, 96),
        #                 cv2.FONT_HERSHEY_SIMPLEX, 1.1, (40, 110, 40), 2)
        #     image_path= STATS_PATH / f"{split}_{metric}.png"
        #     if not cv2.imwrite(str(image_path), image):
        #         raise OSError(f"Could not write statistics image: {image_path}")
        print(f"{metric} on {split}: {score * 100:.5f} %")
    print()

    if create_files:
        matrix: np.ndarray= confusion_matrix(y_true, y_pred, labels=class_ids)
        cell_size: int= max(28, min(56, 1200 // max(len(class_ids), 1)))
        label_width: int= 180
        header_height: int= 50
        image: np.ndarray= np.full((header_height +len(class_ids) *cell_size,
                        label_width +len(class_ids) *cell_size, 3), 255, dtype=np.uint8)
        cv2.putText(
            img=image,
            text="Actual row / predicted column",
            org=(5, 28),
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=0.45,
            color=(35, 35, 35),
            thickness=1,
        )
        for row, gloss in enumerate(labels):
            y0= header_height +row *cell_size
            cv2.putText(image, f"{row}: {gloss}", (5, y0 +cell_size // 2 +5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (35, 35, 35), 1)
            for col in range(len(class_ids)):
                x0= label_width +col *cell_size
                cv2.putText(image, str(col), (x0 +3, 42),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.3, (35, 35, 35), 1)
                intensity= int(255 *(1 -matrix[row, col] / max(matrix.max(), 1)))
                cv2.rectangle(image, (x0, y0), (x0 +cell_size, y0 +cell_size),
                              (intensity, 220, intensity), thickness=-1)
                cv2.rectangle(image, (x0, y0), (x0 +cell_size, y0 +cell_size),
                              (180, 180, 180), thickness=1)
                cv2.putText(image, str(matrix[row, col]),
                            (x0 +3, y0 +cell_size // 2 +5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (20, 20, 20), 1)
        matrix_path= STATS_PATH / f"{split}_confusion_matrix.png"
        if not cv2.imwrite(str(matrix_path), image):
            raise OSError(f"Could not write confusion matrix image: {matrix_path}")


def q_lessthan_p1_padding(video_annotation: dict, q_frame: int) -> list[dict]:
    '''
    padding start till end
    '''
    q_imgs: int= len(video_annotation[KEY_LANDMARK])
    assert q_imgs < q_frame
    if q_imgs == 1:
        return [{
            KEY_PFOLDER: video_annotation[KEY_PFOLDER],
            KEY_LANDMARK: [
                dict(
                    video_annotation[KEY_LANDMARK][0]
                ).copy()
                for _ in range(q_frame)
            ]
        }]

    q2be_created: int= q_frame -q_imgs +1
    output: list[dict]= []
    for init_idx in range(q2be_created):
        output.append({
            KEY_PFOLDER: video_annotation[KEY_PFOLDER],
            KEY_LANDMARK: [],
        })

        output[-1][KEY_LANDMARK].extend([
            dict(
                video_annotation[KEY_LANDMARK][0]
            ).copy()
            for _ in range(init_idx)
        ])
        output[-1][KEY_LANDMARK].extend([
            dict(
                el
            ).copy()
            for el in video_annotation[KEY_LANDMARK]
        ])
        output[-1][KEY_LANDMARK].extend([
            dict(
                video_annotation[KEY_LANDMARK][-1]
            ).copy()
            for _ in range(
                q_frame -len(output[-1][KEY_LANDMARK])
            )
        ])
        assert len(output[-1][KEY_LANDMARK]) == q_frame, "incorrect implementation on q_lessthan_p1_padding(..)"
    assert len(output) == q2be_created

    return output
def q_lessthan_p2_spread_n_fill(video_annotation: dict, q_frame: int) -> list[dict]:
    '''
    Spread elements2ratio times, and fill2use all elements.
    '''
    q_imgs: int= len(video_annotation[KEY_LANDMARK])
    assert 0 < q_imgs < q_frame

    ratio: int= ceil(q_frame/q_imgs)
    q2remove: int= ratio*q_imgs -q_frame
    q_max_on_img2remove: int= ratio -1
    q_imgs2adjust: int= ceil(q2remove/q_max_on_img2remove) if 0<q2remove else 0

    output: list[dict]= []
    for shift in range(q_imgs if 0<q2remove else 1):
        start_idx: int= (q_imgs -q_imgs2adjust +shift) % q_imgs if q2remove else 0
        spread: list= [
            dict(
                an_img_details
            ).copy()
            for idx, an_img_details in enumerate(video_annotation[KEY_LANDMARK]) # 1st2run
            for _ in range(ratio -min( # then repeat
                q_max_on_img2remove,
                max(0, q2remove -((idx-start_idx) % q_imgs)*q_max_on_img2remove),
            ))
        ]
        output.append({
            KEY_PFOLDER: video_annotation[KEY_PFOLDER],
            KEY_LANDMARK: spread,
        })
        assert len(spread) == q_frame, "incorrect implementation on q_lessthan_p2_spread_n_fill(..)"

    return output
def q_lessthan_p3_spread(video_annotation: dict, q_frame: int) -> list[dict]:
    '''
    spread out via ceil( ... )
    use x1, x1, x1, x2, x2, ..., xa, xa --> len q_frame, eg. this for ratio= 3
    use x2, x2, x2, x3, x3, ..., xb, xb --> len q_frame
    use x3, x3, x3, x4, x4, ..., xc, xc --> len q_frame
    ...
    '''
    q_imgs: int= len(video_annotation[KEY_LANDMARK])
    assert q_imgs < q_frame

    ratio: int= ceil(q_frame/q_imgs)
    q2be_created: int= q_imgs -ceil(q_frame/ratio) +1
    output: list[dict]= []
    for init_idx in range(q2be_created):
        output.append({
            KEY_PFOLDER: video_annotation[KEY_PFOLDER],
            KEY_LANDMARK: [],
        })
        for an_img_detail in video_annotation[KEY_LANDMARK][
            init_idx:init_idx +ceil(q_frame/ratio)
        ]:
            output[-1][KEY_LANDMARK].extend(
                [
                    dict(
                        an_img_detail
                    ).copy()
                    for _ in range(ratio)
                ]
            )
        output[-1][KEY_LANDMARK]= output[-1][KEY_LANDMARK][:q_frame]
        assert len(output[-1][KEY_LANDMARK]) == q_frame
    assert len(output) == q2be_created

    return output
def q_equalto_p4_little_rest(video_annotation: dict, q_frame: int) -> list[dict]:
    '''
    1st is [x1, x2, ..., x_q_frame]
    then [x1, x1, x2, x3, ... ,x(q_frame-1)]
    then [x1, x2, x2, x3, ... ,x(q_frame-1)]
    ...
    then [x1, x2, x3, x4, ... ,x(q_frame-1) ,x(q_frame-1)]
    then [x2, x3, x4, ... ,x_q_frame ,x_q_frame]
    then [x2, x2, x3, ..., x_q_frame]
    then [x2, x3, x3, ..., x_q_frame]
    ...
    then [x2, x3, x4, ... ,x(q_frame-1) ,x(q_frame-1), x_q_frame]
    '''
    assert len(video_annotation[KEY_LANDMARK]) == q_frame

    output: list[dict]= []
    output.append({
        KEY_PFOLDER: video_annotation[KEY_PFOLDER],
        KEY_LANDMARK: [dict(el).copy() for el in video_annotation[KEY_LANDMARK]],
    })

    # -- start double
    output.append({
        KEY_PFOLDER: video_annotation[KEY_PFOLDER],
        KEY_LANDMARK: [dict(video_annotation[KEY_LANDMARK][0]).copy()],
    })
    output[-1][KEY_LANDMARK].extend([
        dict(el).copy()
        for el in video_annotation[KEY_LANDMARK][:-1]
    ])

    # -- end double
    output.append({
        KEY_PFOLDER: video_annotation[KEY_PFOLDER],
        KEY_LANDMARK: [dict(el).copy() for el in video_annotation[KEY_LANDMARK][1:]],
    })
    output[-1][KEY_LANDMARK].append(
        dict(video_annotation[KEY_LANDMARK][-1]).copy(),
    )

    for idx in range(
        1,
        len(video_annotation[KEY_LANDMARK]) -1,
    ):
        output.append({
            KEY_PFOLDER: video_annotation[KEY_PFOLDER],
            KEY_LANDMARK: [dict(el).copy() for el in video_annotation[KEY_LANDMARK][1:]],
        })
        output[-1][KEY_LANDMARK].insert(
            idx,
            dict(video_annotation[KEY_LANDMARK][idx]).copy(),
        )

        output.append({
            KEY_PFOLDER: video_annotation[KEY_PFOLDER],
            KEY_LANDMARK: [dict(el).copy() for el in video_annotation[KEY_LANDMARK][:-1]],
        })
        output[-1][KEY_LANDMARK].insert(
            idx,
            dict(video_annotation[KEY_LANDMARK][idx]).copy(),
        )
    q_elements: int= (len(video_annotation[KEY_LANDMARK])-2)*2 +2 +1
    assert len(output) == q_elements

    return output
def q_greaterthan_p5_g_multiples(video_annotation: dict, q_frame: int) -> list[dict]:
    '''
    q_imgs, quantity of images
    balanced use of elements via floor(q_imgs/q_frame)
    '''
    q_imgs: int= len(video_annotation[KEY_LANDMARK])
    assert q_imgs > q_frame

    ratio: int= floor( len(video_annotation[KEY_LANDMARK])/q_frame )
    remains: int= q_imgs -ratio*q_frame
    output: list[dict]= []
    for idx_init in range(remains+1):
        for a_mod in range(ratio):
            output.append({
                KEY_PFOLDER: video_annotation[KEY_PFOLDER],
                KEY_LANDMARK: [],
            })
            for idx4target in range(q_frame):
                output[-1][KEY_LANDMARK].append(dict(
                    video_annotation[KEY_LANDMARK][ idx_init +idx4target*ratio +a_mod ]
                ).copy())
            assert len(output[-1][KEY_LANDMARK]) == q_frame
    assert len(output) == (remains+1)*ratio

    return output
def q_greaterthan_or_equal2x_p6_normal_n_speedup_half(video_annotation: dict, q_frame: int) -> list[dict]:
    '''
    on q_frame -> half be at normal speed, while other
    be speed up via floor(remains_from__q_imgs / left_needed2fill_from__q_frame)
    '''
    q_imgs: int= len(video_annotation[KEY_LANDMARK])
    assert q_frame*2 <= q_imgs

    output: list[dict]= []
    half_of_qf: int= floor(q_frame/2)
    remains: int= q_imgs -half_of_qf
    ratio4remains: int= floor(remains / (q_frame -half_of_qf))
    for idx_init_normal in range(q_imgs):
        extracted: list= []

        if q_imgs < idx_init_normal+half_of_qf:
            '''
            normal speed
            '''
            q_needed: int= (idx_init_normal+half_of_qf) -q_imgs
            extracted.extend([
                dict(el).copy()
                for el in video_annotation[KEY_LANDMARK][:q_needed]
            ])
        if ratio4remains < idx_init_normal:
            '''
            speed up
            '''
            start_speedup: int= idx_init_normal -(q_imgs -half_of_qf)
            if start_speedup < 0:
                start_speedup= 0
            extracted.extend([
                dict(
                    video_annotation[KEY_LANDMARK][idx_img_speedup]
                ).copy()
                for idx_img_speedup in range(
                    start_speedup,
                    idx_init_normal,
                    ratio4remains
                )
            ])
        extracted.extend([
            # normal speed
            dict(el).copy()
            for el in video_annotation[KEY_LANDMARK][
                idx_init_normal:
                idx_init_normal +half_of_qf # noProbOnLast ie. q el == 1,
                # due2python handle that just fine
                # eg. arr= [1,2,3,4], then arr[3:10] be [4]
            ]
        ])
        if idx_init_normal+half_of_qf < q_imgs:
            '''
            speed up
            '''
            extracted.extend([
                dict(
                    video_annotation[KEY_LANDMARK][idx_img_speedup]
                ).copy()
                for idx_img_speedup in range(
                    idx_init_normal +half_of_qf,
                    q_imgs,
                    ratio4remains,
                )
            ])
        for idx_s in range(len(extracted)-q_frame +1):
            output.append({
                KEY_PFOLDER: video_annotation[KEY_PFOLDER],
                KEY_LANDMARK: extracted[idx_s:idx_s+q_frame],
            })
            assert len(output[-1][KEY_LANDMARK]) == q_frame, f'q_greaterthan_or_equal2x_p6_normal_n_speedup_half(..) err: q_imgs {q_imgs}, idx {idx_init_normal}, len {len(output[-1][KEY_LANDMARK])}'

    return output
def q_greaterthan_or_equal2x_p7_normal_n_speedup_2third(video_annotation: dict, q_frame: int) -> list[dict]:
    '''
    on q_frame -> 1/3 be at normal speed, while 2/3
    be speed up via floor(remains_from__q_imgs / left_needed2fill_from__q_frame)
    '''
    q_imgs: int= len(video_annotation[KEY_LANDMARK])
    assert q_frame*2 <= q_imgs

    output: list[dict]= []
    a_third_of_qf: int= floor(q_frame/3)
    remains: int= q_imgs -a_third_of_qf
    ratio4remains: int= floor(remains / (q_frame -a_third_of_qf)) # due2 a_third_of_qf be normal speed
    for idx_init_normal in range(q_imgs):
        extracted: list= []

        if q_imgs < idx_init_normal+a_third_of_qf:
            '''
            normal speed
            '''
            q_needed: int= (idx_init_normal+a_third_of_qf) -q_imgs
            extracted.extend([
                dict(el).copy()
                for el in video_annotation[KEY_LANDMARK][:q_needed]
            ])
        if ratio4remains < idx_init_normal:
            '''
            speed up
            '''
            start_speedup: int= idx_init_normal -(q_imgs -a_third_of_qf)
            if start_speedup < 0:
                start_speedup= 0
            extracted.extend([
                dict(
                    video_annotation[KEY_LANDMARK][idx_img_speedup]
                ).copy()
                for idx_img_speedup in range(
                    start_speedup,
                    idx_init_normal,
                    ratio4remains
                )
            ])
        extracted.extend([
            # normal speed
            dict(el).copy()
            for el in video_annotation[KEY_LANDMARK][
                idx_init_normal:
                idx_init_normal +a_third_of_qf # noProbOnLast ie. q el == 1,
                # due2python handle that just fine
                # eg. arr= [1,2,3,4], then arr[3:10] be [4]
            ]
        ])
        if idx_init_normal+a_third_of_qf < q_imgs:
            '''
            speed up
            '''
            extracted.extend([
                dict(
                    video_annotation[KEY_LANDMARK][idx_img_speedup]
                ).copy()
                for idx_img_speedup in range(
                    idx_init_normal +a_third_of_qf,
                    q_imgs,
                    ratio4remains,
                )
            ])
        for idx_s in range(len(extracted)-q_frame +1):
            output.append({
                KEY_PFOLDER: video_annotation[KEY_PFOLDER],
                KEY_LANDMARK: extracted[idx_s:idx_s+q_frame],
            })
            assert len(output[-1][KEY_LANDMARK]) == q_frame, f'q_greaterthan_or_equal2x_p7_normal_n_speedup_2third(..) err: q_imgs {q_imgs}, idx {idx_init_normal}, len {len(output[-1][KEY_LANDMARK])}'

    return output
def q_greaterthan_p8_continues(video_annotation: dict, q_frame: int) -> list[dict]:
    '''
    simply do
    [x1, x2, ..., x(q_frame)]
    [x2, x3, ..., x(q_frame+1)]
    ...
    [x(q_imgs -q_frame +1), x(q_imgs -q_frame +2), ..., x(q_imgs)]
    '''
    q_imgs: int= len(video_annotation[KEY_LANDMARK])
    assert q_frame < q_imgs

    output: list[dict]= []
    for idx in range(q_imgs-q_frame +1):
        output.append({
            KEY_PFOLDER: video_annotation[KEY_PFOLDER],
            KEY_LANDMARK: [
                dict(
                    el
                ).copy()
                for el in video_annotation[KEY_LANDMARK][idx:idx+q_frame]
            ],
        })
        assert len(output[-1][KEY_LANDMARK]) == q_frame, 'err: incorrect implementation on q_greaterthan_p7_continues(..)'

    return output
def check_file_exists(video: dict) -> None:
    if len(video[KEY_LANDMARK]) != QUANTITY_FRAME:
        raise ValueError(f"{video[KEY_PFOLDER]} has {len(video[KEY_LANDMARK])} image, should be {QUANTITY_FRAME}")

    if not (LANDMARK_DIR /video[KEY_PFOLDER]).exists():
        raise FileNotFoundError(f"error: {video[KEY_PFOLDER]} doesn't exists")

    for an_img_detail in video[KEY_LANDMARK]:
        if not (LANDMARK_DIR /video[KEY_PFOLDER] /an_img_detail[KEY_FILE]).exists():
            raise FileNotFoundError(f"error: {video[KEY_PFOLDER]}/{an_img_detail[KEY_FILE]} doesn't exists")
def flatten_and_check_dataset(dataset: list[dict], split: str) -> list[dict]:
    '''
    flattens dataset to just dataset elements and checks file that they exists
    input( dataset ) be of [
        {
            KEY_G: str,
            split( KEY_TRAIN|KEY_VAL|KEY_TEST ): [...]
        }
    ]
    -----------------------
    returns list[dict] of [
        {
            KEY_GID: int,
            KEY_PFOLDER: str,
            KEY_LANDMARK: [ -- length of KEY_LANDMARK --> QUANTITY_FRAME
                {
                    KEY_FILE: str,
                    KEY_FACE: bool,
                    KEY_POSE: bool,
                    KEY_LHAND: bool,
                    KEY_RHAND: bool,
                },
                ...
            ]
        }
    ]
    '''
    output: list[dict]= []
    for idx_g, a_gloss in enumerate(dataset):
        for a_video in a_gloss[split]:
            check_file_exists(a_video)
            output.append({
                KEY_GID: idx_g,
                KEY_PFOLDER: a_video[KEY_PFOLDER],
                KEY_LANDMARK: a_video[KEY_LANDMARK],
            })
    return output
def extract1per_video_ds_annotation_split(
    dataset: list[dict],
    split: str,
    q_frame: int,
) -> list[dict]:
    '''
    for each video only 1 dataset element be extracted
    -----------------------
    returns list[dict] of [
        {
            KEY_GID: int,
            KEY_PFOLDER: str,
            KEY_LANDMARK: [ -- length of KEY_LANDMARK --> QUANTITY_FRAME
                {
                    KEY_FILE: str,
                    KEY_FACE: bool,
                    KEY_POSE: bool,
                    KEY_LHAND: bool,
                    KEY_RHAND: bool,
                },
                ...
            ]
        }
    ]
    '''
    # assert split in (KEY_TRAIN, KEY_VAL, KEY_TEST), due2already check on dataset_generator(...)

    output: list[dict]= []
    for a_gloss in dataset:
        ds_elements_per_gloss: list[dict]= []
        for a_video in a_gloss[split]:
            elements_on_a_video: list[dict]= []
            if len(a_video[KEY_LANDMARK]) < q_frame:
                # # part 1
                # elements: list[dict]= q_lessthan_p1_padding(a_video, q_frame=q_frame)
                # elements_on_a_video.extend(elements)
                # q_added+= len(elements)

                # part 2
                elements= q_lessthan_p2_spread_n_fill(a_video, q_frame=q_frame)
                elements_on_a_video.extend([ elements[0] ])

                # # part 3
                # elements= q_lessthan_p3_spread(a_video, q_frame=q_frame)
                # elements_on_a_video.extend(elements)
                # q_added+= len(elements)

            elif len(a_video[KEY_LANDMARK]) == q_frame:
                # part 4
                elements: list[dict]= q_equalto_p4_little_rest(a_video, q_frame=q_frame)
                elements_on_a_video.extend([ elements[0] ])

            else:
                # # part 5
                # elements: list[dict]= q_greaterthan_p5_g_multiples(a_video, q_frame=q_frame)
                # elements_on_a_video.extend(elements)
                #
                # if q_frame*2 <= len(a_video[KEY_LANDMARK]):
                #     # part 6
                #     elements= q_greaterthan_or_equal2x_p6_normal_n_speedup_half(a_video, q_frame=q_frame)
                #     elements_on_a_video.extend(elements)
                #
                #     # part 7
                #     elements= q_greaterthan_or_equal2x_p7_normal_n_speedup_2third(a_video, q_frame=q_frame)
                #     elements_on_a_video.extend(elements)

                # part 8
                elements: list[dict]= q_greaterthan_p8_continues(a_video, q_frame=q_frame)
                elements_on_a_video.extend([ elements[0] ])
            ds_elements_per_gloss.extend(elements_on_a_video)
        output.append({
            KEY_G: a_gloss[KEY_G],
            split: ds_elements_per_gloss,
        })

    return flatten_and_check_dataset(output, split)
def extract2mimic_live4many_ds_annotation_split(
    dataset: list[dict],
    split: str,
    q_frame: int,
    q_pervideo_notstrict: int,
    show_dist: bool=False,
) -> list[dict]:
    '''
    if q_pervideo_notstrict is -1, then use all elements on train XOR test
    -----------------------
    returns list[dict] of [
        {
            KEY_GID: int,
            KEY_PFOLDER: str,
            KEY_LANDMARK: [ -- length of KEY_LANDMARK --> QUANTITY_FRAME
                {
                    KEY_FILE: str,
                    KEY_FACE: bool,
                    KEY_POSE: bool,
                    KEY_LHAND: bool,
                    KEY_RHAND: bool,
                },
                ...
            ]
        }
    ]
    '''
    # assert split in (KEY_TRAIN, KEY_VAL, KEY_TEST), due2already check on dataset_generator(...)
    assert q_pervideo_notstrict == -1 or 0 < q_pervideo_notstrict

    output: list[dict]= []
    min_element_count_on_gloss: int= 99_999_999
    min_element_count_on_video: int= 99_999_999
    if show_dist:
        print(f"---- dataset {split} -- elements(obeys QUANTITY_FRAME) count ----")
    for a_gloss in dataset:
        ds_elements_per_gloss: list[dict]= []
        ds_elements_notused: list[dict]= []
        pergloss_pervideo_count: list[int]= []
        for a_video in a_gloss[split]:
            elements_on_a_video: list[dict]= []
            if len(a_video[KEY_LANDMARK]) < q_frame:
                q_added: int= 0

                # # part 1
                # elements: list[dict]= q_lessthan_p1_padding(a_video, q_frame=q_frame)
                # elements_on_a_video.extend(elements)
                # q_added+= len(elements)

                # part 2
                elements= q_lessthan_p2_spread_n_fill(a_video, q_frame=q_frame)
                elements_on_a_video.extend(elements)
                q_added+= len(elements)

                # # part 3
                # elements= q_lessthan_p3_spread(a_video, q_frame=q_frame)
                # elements_on_a_video.extend(elements)
                # q_added+= len(elements)

                if q_added < min_element_count_on_video:
                    min_element_count_on_video= q_added
                pergloss_pervideo_count.append(q_added)
            elif len(a_video[KEY_LANDMARK]) == q_frame:
                # part 4
                elements: list[dict]= q_equalto_p4_little_rest(a_video, q_frame=q_frame)
                elements_on_a_video.extend(elements)

                if len(elements) < min_element_count_on_video:
                    min_element_count_on_video= len(elements)
                pergloss_pervideo_count.append(len(elements))
            else:
                q_added: int= 0

                # # part 5
                # elements: list[dict]= q_greaterthan_p5_g_multiples(a_video, q_frame=q_frame)
                # elements_on_a_video.extend(elements)
                # q_added+= len(elements)
                #
                # if q_frame*2 <= len(a_video[KEY_LANDMARK]):
                #     # part 6
                #     elements= q_greaterthan_or_equal2x_p6_normal_n_speedup_half(a_video, q_frame=q_frame)
                #     elements_on_a_video.extend(elements)
                #     q_added+= len(elements)
                #
                #     # part 7
                #     elements= q_greaterthan_or_equal2x_p7_normal_n_speedup_2third(a_video, q_frame=q_frame)
                #     elements_on_a_video.extend(elements)
                #     q_added+= len(elements)

                # part 8
                elements= q_greaterthan_p8_continues(a_video, q_frame=q_frame)
                elements_on_a_video.extend(elements)
                q_added+= len(elements)

                if q_added < min_element_count_on_video:
                    min_element_count_on_video= q_added
                pergloss_pervideo_count.append(q_added)


            if 0 < q_pervideo_notstrict:
                if len(elements_on_a_video) <= q_pervideo_notstrict:
                    ds_elements_per_gloss.extend(elements_on_a_video)
                else:
                    ds_elements_per_gloss.extend(elements_on_a_video[:q_pervideo_notstrict])
                    ds_elements_notused.extend(elements_on_a_video[   q_pervideo_notstrict:])
            else:
                ds_elements_per_gloss.extend(elements_on_a_video)


        if 0 < q_pervideo_notstrict:
            # -- fill missing due2target --> q_elements_per_g, ie. elements per gloss
            # due2above only appends int(q_pervideo_notstrict) or less than int(q_pervideo_notstrict)
            q_elements_per_g: int= q_pervideo_notstrict*len(a_gloss[split])
            if len(ds_elements_per_gloss) < q_elements_per_g:
                q_missing_elements: int= q_elements_per_g -len(ds_elements_per_gloss)
                assert q_missing_elements <= len(ds_elements_notused), f"please set less q_pervideo {q_pervideo_notstrict}" # due2mandatory enough dataset

                ds_elements_per_gloss.extend(ds_elements_notused[:q_missing_elements])
            assert len(ds_elements_per_gloss) == q_elements_per_g
        output.append({
            KEY_G: a_gloss[KEY_G],
            split: ds_elements_per_gloss,
        })

        if show_dist:
            print(f"-- gloss( {output[-1][KEY_G]} ) -- quantity elements max: {sum(pergloss_pervideo_count)} --(to)--> {len(output[-1][split])}")
            for idx_video, elements_count_on_a_video in enumerate(pergloss_pervideo_count):
                print(f"    {str(idx_video+1).zfill(3)}: {elements_count_on_a_video}")
            print()
            if len(output[-1][split]) < min_element_count_on_gloss:
                min_element_count_on_gloss= len(output[-1][split])
    if show_dist:
        print('------------------------')
        print(f"minimum elements count on a gloss: {min_element_count_on_gloss}")
        print(f"minimum elements count on a video: {min_element_count_on_video}")
        print('------------------------')

    return flatten_and_check_dataset(output, split)
def extract_ds_annotation_split(
    dataset: list[dict],
    split: str,
    q_pervideo_notstrict: int,
    show_dist: bool=False,
) -> list[dict]:
    '''
    if q_pervideo_notstrict is -1, then use all elements on train XOR test
    -----------------------
    returns list[dict] of [
        {
            KEY_GID: int,
            KEY_PFOLDER: str,
            KEY_LANDMARK: [ -- length of KEY_LANDMARK --> QUANTITY_FRAME
                {
                    KEY_FILE: str,
                    KEY_FACE: bool,
                    KEY_POSE: bool,
                    KEY_LHAND: bool,
                    KEY_RHAND: bool,
                },
                ...
            ]
        }
    ]
    '''
    # assert split in (KEY_TRAIN, KEY_VAL, KEY_TEST), due2already check on dataset_generator(...)
    assert q_pervideo_notstrict == -1 or 0 < q_pervideo_notstrict

    output: list[dict]= []
    min_element_count_on_gloss: int= 99_999_999
    min_element_count_on_video: int= 99_999_999
    if show_dist:
        print(f"---- dataset {split} -- elements(obeys QUANTITY_FRAME) count ----")
    for a_gloss in dataset:
        ds_elements_per_gloss: list[dict]= []
        ds_elements_notused: list[dict]= []
        pergloss_pervideo_count: list[int]= []
        for a_video in a_gloss[split]:
            elements_on_a_video: list[dict]= []
            if len(a_video[KEY_LANDMARK]) < QUANTITY_FRAME:
                q_added: int= 0

                # part 1
                elements: list[dict]= q_lessthan_p1_padding(a_video, q_frame=QUANTITY_FRAME)
                elements_on_a_video.extend(elements)
                q_added+= len(elements)

                # part 2
                elements= q_lessthan_p2_spread_n_fill(a_video, q_frame=QUANTITY_FRAME)
                elements_on_a_video.extend(elements)
                q_added+= len(elements)

                # part 3
                elements= q_lessthan_p3_spread(a_video, q_frame=QUANTITY_FRAME)
                elements_on_a_video.extend(elements)
                q_added+= len(elements)

                if q_added < min_element_count_on_video:
                    min_element_count_on_video= q_added
                pergloss_pervideo_count.append(q_added)
            elif len(a_video[KEY_LANDMARK]) == QUANTITY_FRAME:
                # part 4
                elements: list[dict]= q_equalto_p4_little_rest(a_video, q_frame=QUANTITY_FRAME)
                elements_on_a_video.extend(elements)

                if len(elements) < min_element_count_on_video:
                    min_element_count_on_video= len(elements)
                pergloss_pervideo_count.append(len(elements))
            else:
                q_added: int= 0

                # part 5
                elements: list[dict]= q_greaterthan_p5_g_multiples(a_video, q_frame=QUANTITY_FRAME)
                elements_on_a_video.extend(elements)
                q_added+= len(elements)

                if QUANTITY_FRAME*2 <= len(a_video[KEY_LANDMARK]):
                    # part 6
                    elements= q_greaterthan_or_equal2x_p6_normal_n_speedup_half(a_video, q_frame=QUANTITY_FRAME)
                    elements_on_a_video.extend(elements)
                    q_added+= len(elements)

                    # part 7
                    elements= q_greaterthan_or_equal2x_p7_normal_n_speedup_2third(a_video, q_frame=QUANTITY_FRAME)
                    elements_on_a_video.extend(elements)
                    q_added+= len(elements)

                # part 8
                elements= q_greaterthan_p8_continues(a_video, q_frame=QUANTITY_FRAME)
                elements_on_a_video.extend(elements)
                q_added+= len(elements)

                if q_added < min_element_count_on_video:
                    min_element_count_on_video= q_added
                pergloss_pervideo_count.append(q_added)


            if 0 < q_pervideo_notstrict:
                if len(elements_on_a_video) <= q_pervideo_notstrict:
                    ds_elements_per_gloss.extend(elements_on_a_video)
                else:
                    ds_elements_per_gloss.extend(elements_on_a_video[:q_pervideo_notstrict])
                    ds_elements_notused.extend(elements_on_a_video[   q_pervideo_notstrict:])
            else:
                ds_elements_per_gloss.extend(elements_on_a_video)


        if 0 < q_pervideo_notstrict:
            # -- fill missing due2target --> q_elements_per_g, ie. elements per gloss
            # due2above only appends int(q_pervideo_notstrict) or less than int(q_pervideo_notstrict)
            q_elements_per_g: int= q_pervideo_notstrict*len(a_gloss[split])
            if len(ds_elements_per_gloss) < q_elements_per_g:
                q_missing_elements: int= q_elements_per_g -len(ds_elements_per_gloss)
                assert q_missing_elements <= len(ds_elements_notused), f"please set less q_pervideo {q_pervideo_notstrict}" # due2mandatory enough dataset

                ds_elements_per_gloss.extend(ds_elements_notused[:q_missing_elements])
            assert len(ds_elements_per_gloss) == q_elements_per_g
        output.append({
            KEY_G: a_gloss[KEY_G],
            split: ds_elements_per_gloss,
        })

        if show_dist:
            print(f"-- gloss( {output[-1][KEY_G]} ) -- quantity elements max: {sum(pergloss_pervideo_count)} --(to)--> {len(output[-1][split])}")
            for idx_video, elements_count_on_a_video in enumerate(pergloss_pervideo_count):
                print(f"    {str(idx_video+1).zfill(3)}: {elements_count_on_a_video}")
            print()
            if len(output[-1][split]) < min_element_count_on_gloss:
                min_element_count_on_gloss= len(output[-1][split])
    if show_dist:
        print('------------------------')
        print(f"minimum elements count on a gloss: {min_element_count_on_gloss}")
        print(f"minimum elements count on a video: {min_element_count_on_video}")
        print('------------------------')

    return flatten_and_check_dataset(output, split)


def flip_vertical_y_axis(landmarks) -> np.ndarray:
    '''
    landmarks be of shape (INT, ..., 86, 2)
    '''
    new_landmark= np.array(landmarks).copy()
    new_landmark[..., 0]= 1 -new_landmark[..., 0]
    lhand2rhand: np.ndarray= new_landmark[...,
        Q_W_FACE +Q_W_POSE:
        Q_W_FACE +Q_W_POSE +Q_W_HAND
    ,:].copy()
    rhand2lhand: np.ndarray= new_landmark[...,
        Q_W_FACE +Q_W_POSE +Q_W_HAND:
    ,:].copy()
    new_landmark[...,
        Q_W_FACE +Q_W_POSE:
        Q_W_FACE +Q_W_POSE +Q_W_HAND
    ,:]= rhand2lhand # ie. past was right hand, now be left hand
    new_landmark[...,
        Q_W_FACE +Q_W_POSE +Q_W_HAND:
    ,:]= lhand2rhand # ie. past was left hand, now be right hand

    indices2flip: tuple[tuple, ...]= (
        # -- face --
        ( 12, 28 ),
        ( 19, 34 ),
        ( 11, 27 ),
        ( 21, 35 ),
        ( 14, 30 ),
        ( 13, 29 ),
        ( 10, 26 ),
        ( 15, 31 ),
        ( 18, 33 ),
        (  7, 23 ),
        ( 16, 32 ),
        (  9, 25 ),
        (  8, 24 ),

        # -- pose --
        ( 37, 36 ),
        ( 43, 42 ),
        ( 39, 38 ),
        ( 41, 40 ),
    )
    # -- flip index pair face
    # -- ( 12, 28 )
    for p_a, p_b in indices2flip:
        tmp= new_landmark[..., p_a:p_a+1, :].copy()
        new_landmark[..., p_a:p_a+1, :]= new_landmark[..., p_b:p_b+1, :].copy()
        new_landmark[..., p_b:p_b+1, :]= tmp

    return new_landmark
def loadnpfiles(annotation: dict) -> list[np.ndarray]:
    '''
    annotation is dict having keys
    -- KEY_GID: int
    -- KEY_PFOLDER: str
    -- KEY_LANDMARK: list[dict]
    '''
    output: list[np.ndarray]= []
    for an_img_detail in annotation[KEY_LANDMARK]:
        with open(
            LANDMARK_DIR /annotation[KEY_PFOLDER] /an_img_detail[KEY_FILE],
            'rb',
        ) as f:
            an_img_landmarks: np.ndarray= np.load(f)
            assert an_img_landmarks.shape == (86, 2)
            if not an_img_detail[KEY_LHAND]:
                an_img_landmarks[
                    Q_W_FACE+Q_W_POSE:
                    Q_W_FACE+Q_W_POSE+Q_W_HAND,
                    :
                ]= (
                    float(an_img_landmarks[LM_IDX_LEFT_ARM_TIP][0]),
                    float(an_img_landmarks[LM_IDX_LEFT_ARM_TIP][1]),
                )
            if not an_img_detail[KEY_RHAND]:
                an_img_landmarks[
                    Q_W_FACE+Q_W_POSE+Q_W_HAND:,
                    :
                ]= (
                    float(an_img_landmarks[LM_IDX_RIGHT_ARM_TIP][0]),
                    float(an_img_landmarks[LM_IDX_RIGHT_ARM_TIP][1]),
                )
            output.append(an_img_landmarks)

    return output
def from86extract87andflip(annotation: dict) -> list[np.ndarray]:
    '''
    annotation dict has keys
    -- KEY_GID: int
    -- KEY_PFOLDER_FROM: Path
    -- KEY_PFOLDER: str
    -- KEY_LANDMARK: list[dict] of length QUANTITY_FRAME
    '''
    output: list[list[np.ndarray]]|np.ndarray= [loadnpfiles(annotation)]
    output.append(flip_vertical_y_axis(output[0]).tolist())
    # output of shape (2, QUANTITY_FRAME, 86, 2)
    output= np.pad(
        array=np.array(output),
        pad_width=((0, 0), (0, 0), (0, 1), (0, 0)), # due2on axis=-2 after
        mode='constant',
        constant_values=0.0,
    )
    for idx, an_img_detail in enumerate(annotation[KEY_LANDMARK]):
        if an_img_detail[KEY_LHAND]:
            output[0, idx, 86, 0]= 1.0
            output[1, idx, 86, 1]= 1.0
        else:
            output[0, idx, 86, 0]= 0.0
            output[1, idx, 86, 1]= 0.0

        if an_img_detail[KEY_RHAND]:
            output[0, idx, 86, 1]= 1.0
            output[1, idx, 86, 0]= 1.0
        else:
            output[0, idx, 86, 1]= 0.0
            output[1, idx, 86, 0]= 0.0

    return [output[0], output[1]]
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
    if not (hasLandmarks["face"] or hasLandmarks["pose"] or hasLandmarks["left_hand"] or hasLandmarks["right_hand"]):
        return landmarks
    norm: list= []
    if hasLandmarks['face']:
        norm.extend(landmarks[
            :len(WORTHY_FACE_IDX)
        ])
    if hasLandmarks['pose']:
        norm.extend(landmarks[
            len(WORTHY_FACE_IDX):
            len(WORTHY_FACE_IDX) +len(WORTHY_POSE_IDX)
        ])
    if hasLandmarks['left_hand']:
        norm.extend(landmarks[
            len(WORTHY_FACE_IDX) +len(WORTHY_POSE_IDX):
            len(WORTHY_FACE_IDX) +len(WORTHY_POSE_IDX) +Q_W_HAND
        ])
    if hasLandmarks['right_hand']:
        norm.extend(landmarks[
            len(WORTHY_FACE_IDX) +len(WORTHY_POSE_IDX) +Q_W_HAND:
        ])
    norm= normalizeLandmarks(landmarks=norm, original_shape=original_shape)

    out_landmark: list= []
    # -- face landmarks --
    if hasLandmarks["face"]:
        out_landmark.extend(norm[:len(WORTHY_FACE_IDX)])
    else:
        out_landmark.extend(np.zeros(
            (
                len(WORTHY_FACE_IDX),
                2
            )).tolist()
        )

    # -- pose landmarks --
    if hasLandmarks["pose"]:
        if hasLandmarks["face"]:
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
    if hasLandmarks["left_hand"]:
        if hasLandmarks["face"] and hasLandmarks["pose"]:
            out_landmark.extend(norm[
                len(WORTHY_FACE_IDX) +len(WORTHY_POSE_IDX):
                len(WORTHY_FACE_IDX) +len(WORTHY_POSE_IDX) +Q_W_HAND
            ])
        elif hasLandmarks["face"]:
            out_landmark.extend(norm[
                len(WORTHY_FACE_IDX):
                len(WORTHY_FACE_IDX) +Q_W_HAND
            ])
        elif hasLandmarks["pose"]:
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
    if hasLandmarks["right_hand"]:
        if hasLandmarks["face"] and hasLandmarks["pose"] and hasLandmarks["left_hand"]:
            out_landmark.extend(norm[
                len(WORTHY_FACE_IDX) +len(WORTHY_POSE_IDX) +Q_W_HAND:
            ])
        elif hasLandmarks["face"] and hasLandmarks["pose"]:
            out_landmark.extend(norm[
                len(WORTHY_FACE_IDX) +len(WORTHY_POSE_IDX):
            ])
        elif hasLandmarks["face"] and hasLandmarks["left_hand"]:
            out_landmark.extend(norm[
                len(WORTHY_FACE_IDX) +Q_W_HAND:
            ])
        elif hasLandmarks["pose"] and hasLandmarks["left_hand"]:
            out_landmark.extend(norm[
                len(WORTHY_POSE_IDX) +Q_W_HAND:
            ])
        elif hasLandmarks["face"]:
            out_landmark.extend(norm[
                len(WORTHY_FACE_IDX):
            ])
        elif hasLandmarks["pose"]:
            out_landmark.extend(norm[
                len(WORTHY_POSE_IDX):
            ])
        elif hasLandmarks["left_hand"]:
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
    #     +Q_W_HAND *2,
    #     2
    # )
    return out_landmark # ie. output shape (86, 2)
def rm_left_hand(landmarks: list[np.ndarray], annotations: list[dict]) -> list[np.ndarray]:
    output: list[np.ndarray]= []
    for idx, an_img_detail in enumerate(annotations):
        tmp: np.ndarray= np.array(landmarks[idx]).copy()
        tmp[
            Q_W_FACE +Q_W_POSE:
            Q_W_FACE +Q_W_POSE +Q_W_HAND
        ]= 0.0
        tmp= np.array(normalizeWorthyLandmarkWrapper(
            landmarks=tmp.tolist(),
            original_shape=(300, 300),
            hasLandmarks={
                KEY_FACE: an_img_detail[KEY_FACE],
                KEY_POSE: an_img_detail[KEY_POSE],
                KEY_LHAND: False,
                KEY_RHAND: an_img_detail[KEY_RHAND],
            },
        ))
        output.append(tmp)
    return output
def rm_left_hand_from86extract87andflip(annotation: dict) -> list[np.ndarray]:
    '''
    annotation dict has keys
    -- KEY_GID: int
    -- KEY_PFOLDER_FROM: Path
    -- KEY_PFOLDER: str
    -- KEY_LANDMARK: list[dict] of length QUANTITY_FRAME
    '''
    output: list[list[np.ndarray]]|np.ndarray= [rm_left_hand(
        landmarks=loadnpfiles(annotation),
        annotations=annotation[KEY_LANDMARK],
    )]
    output.append(flip_vertical_y_axis(output[0]).tolist())
    # output of shape (2, QUANTITY_FRAME, 86, 2)
    output= np.pad(
        array=np.array(output),
        pad_width=((0, 0), (0, 0), (0, 1), (0, 0)), # due2on axis=-2 after
        mode='constant',
        constant_values=0.0,
    )
    for idx, an_img_detail in enumerate(annotation[KEY_LANDMARK]):
        # -- for left hand, removed
        output[0, idx, 86, 0]= 0.0 # due to rm left hand be 0.0
        output[1, idx, 86, 1]= 0.0 # due to rm left hand be 0.0, due2for flip

        if an_img_detail[KEY_RHAND]:
            output[0, idx, 86, 1]= 1.0
            output[1, idx, 86, 0]= 1.0
        else:
            output[0, idx, 86, 1]= 0.0
            output[1, idx, 86, 0]= 0.0

    return [output[0], output[1]]


def model_prediction(
    model,
    dataset: list[dict],
    batch_size: int=BATCH,
) -> tuple[list[int], list[int]]:
    out_predicted: list[int]= []
    out_actual: list[int]= []

    for idx_start in range(0, len(dataset), batch_size):
        batch_x_ds_elements__nums: list[np.ndarray]= []

        for a_ds_element in dataset[idx_start:idx_start+batch_size]:
            batch_x_ds_elements__nums.extend(from86extract87andflip(a_ds_element))
            out_actual.extend([a_ds_element[KEY_GID], a_ds_element[KEY_GID]])
        out_predicted.extend(np.argmax(model.predict(
            x=np.array(batch_x_ds_elements__nums),
            batch_size=len(batch_x_ds_elements__nums)
        ), axis=-1).tolist())

    return (out_actual, out_predicted)


def main() -> None:
    ds_annotations: list[dict]= load_dataset_annotations(
        trim_train=True
    )


    ds_annotations_diff: dict= {
        'only1per_video': {
            KEY_TRAIN: extract1per_video_ds_annotation_split(
                dataset=ds_annotations,
                split=KEY_TRAIN,
                q_frame=QUANTITY_FRAME,
            ),
            KEY_VAL: extract1per_video_ds_annotation_split(
                dataset=ds_annotations,
                split=KEY_VAL,
                q_frame=QUANTITY_FRAME,
            ),
            KEY_TEST: extract1per_video_ds_annotation_split(
                dataset=ds_annotations,
                split=KEY_TEST,
                q_frame=QUANTITY_FRAME,
            ),
        },
        'mimic_live4many': {
            KEY_TRAIN: extract2mimic_live4many_ds_annotation_split(
                dataset=ds_annotations,
                split=KEY_TRAIN,
                q_frame=QUANTITY_FRAME,
                q_pervideo_notstrict=9,
                show_dist=False,
            ),
            KEY_VAL: extract2mimic_live4many_ds_annotation_split(
                dataset=ds_annotations,
                split=KEY_VAL,
                q_frame=QUANTITY_FRAME,
                q_pervideo_notstrict=4,
                show_dist=False,
            ),
            KEY_TEST: extract2mimic_live4many_ds_annotation_split(
                dataset=ds_annotations,
                split=KEY_TEST,
                q_frame=QUANTITY_FRAME,
                q_pervideo_notstrict=10,
                show_dist=False,
            ),
        },
        'ds_extractor': {
            KEY_TRAIN: extract_ds_annotation_split(
                dataset=ds_annotations,
                split=KEY_TRAIN,
                q_pervideo_notstrict=Q_PERVID_NS_TRAIN,
                show_dist=False,
            ),
            KEY_VAL: extract_ds_annotation_split(
                dataset=ds_annotations,
                split=KEY_VAL,
                q_pervideo_notstrict=Q_PERVID_NS_VAL,
                show_dist=False,
            ),
            KEY_TEST: extract_ds_annotation_split(
                dataset=ds_annotations,
                split=KEY_TEST,
                q_pervideo_notstrict=Q_PERVID_NS_TEST,
                show_dist=False,
            ),
        }
    }
    model= load_model(str(MODEL_PATH))
    with open(LABEL_PATH, 'r') as f:
        labels: list[str]= loadJson(f)
    results: dict= {
        'only1per_video': {
            KEY_TRAIN: model_prediction(
                model,
                ds_annotations_diff['only1per_video'][KEY_TRAIN],
            ),
            KEY_VAL: model_prediction(
                model,
                ds_annotations_diff['only1per_video'][KEY_VAL],
            ),
            KEY_TEST: model_prediction(
                model,
                ds_annotations_diff['only1per_video'][KEY_TEST],
            ),
        },
        'mimic_live4many': {
            KEY_TRAIN: model_prediction(
                model,
                ds_annotations_diff['mimic_live4many'][KEY_TRAIN],
            ),
            KEY_VAL: model_prediction(
                model,
                ds_annotations_diff['mimic_live4many'][KEY_VAL],
            ),
            KEY_TEST: model_prediction(
                model,
                ds_annotations_diff['mimic_live4many'][KEY_TEST],
            ),
        },
        'ds_extractor': {
            KEY_TRAIN: model_prediction(
                model,
                ds_annotations_diff['ds_extractor'][KEY_TRAIN],
            ),
            KEY_VAL: model_prediction(
                model,
                ds_annotations_diff['ds_extractor'][KEY_VAL],
            ),
            KEY_TEST: model_prediction(
                model,
                ds_annotations_diff['ds_extractor'][KEY_TEST],
            ),
        },
    }


    for a_key, a_value in results.items():
        for a_split in (KEY_TRAIN, KEY_VAL, KEY_TEST):
            actual_y_val, pred_y_val= a_value[a_split]
            save_stats(
                split=f"{a_key}_{a_split}",
                y_true=np.array(actual_y_val),
                y_pred=np.array(pred_y_val),
                labels=labels,
                untill=len(labels),
                create_files=True,
            )


if __name__=='__main__':
    '''
    -------------------------
    ---- only1per_video_train ----
    accuracy on only1per_video_train: 99.34211 %
    precision on only1per_video_train: 99.39800 %
    recall on only1per_video_train: 99.34211 %
    f1_score on only1per_video_train: 99.33483 %


    -------------------------
    ---- only1per_video_val ----
    accuracy on only1per_video_val: 84.86842 %
    precision on only1per_video_val: 86.41604 %
    recall on only1per_video_val: 84.86842 %
    f1_score on only1per_video_val: 83.96901 %


    -------------------------
    ---- only1per_video_test ----
    accuracy on only1per_video_test: 92.89474 %
    precision on only1per_video_test: 93.72163 %
    recall on only1per_video_test: 92.89474 %
    f1_score on only1per_video_test: 92.79291 %


    -------------------------
    ---- mimic_live4many_train ----
    accuracy on mimic_live4many_train: 99.81725 %
    precision on mimic_live4many_train: 99.82145 %
    recall on mimic_live4many_train: 99.81725 %
    f1_score on mimic_live4many_train: 99.81696 %


    -------------------------
    ---- mimic_live4many_val ----
    accuracy on mimic_live4many_val: 85.36184 %
    precision on mimic_live4many_val: 86.47370 %
    recall on mimic_live4many_val: 85.36184 %
    f1_score on mimic_live4many_val: 84.41384 %


    -------------------------
    ---- mimic_live4many_test ----
    accuracy on mimic_live4many_test: 92.68421 %
    precision on mimic_live4many_test: 93.78857 %
    recall on mimic_live4many_test: 92.68421 %
    f1_score on mimic_live4many_test: 92.57405 %


    -------------------------
    ---- ds_extractor_train ----
    accuracy on ds_extractor_train: 99.81725 %
    precision on ds_extractor_train: 99.82145 %
    recall on ds_extractor_train: 99.81725 %
    f1_score on ds_extractor_train: 99.81696 %


    -------------------------
    ---- ds_extractor_val ----
    accuracy on ds_extractor_val: 85.30702 %
    precision on ds_extractor_val: 86.02811 %
    recall on ds_extractor_val: 85.30702 %
    f1_score on ds_extractor_val: 84.19705 %


    -------------------------
    ---- ds_extractor_test ----
    accuracy on ds_extractor_test: 92.13450 %
    precision on ds_extractor_test: 93.18940 %
    recall on ds_extractor_test: 92.13450 %
    f1_score on ds_extractor_test: 91.96421 %
    '''
    main()
