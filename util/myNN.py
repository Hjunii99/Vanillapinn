import json
import os
import sys
import time

import argument
import numpy as np
import tensorflow as tf
from _losses import (
    loss_fn,
    use_xla,
)
from conditionalDecorator import conditional_decorator
from custom_activations import swish_activation
from dataTools import checkDataShape, completeDataset
from eager_lbfgs import Struct, lbfgs
from keras import initializers, layers, losses, optimizers, regularizers
from keras.backend import set_floatx
from keras.constraints import max_norm
from keras.layers import *
from keras.models import Model
from prettyPlot.progressBar import print_progress_bar

set_floatx("float64")

# Read command line arguments
args = argument.initArg()

if args.optimized:
    optimized = True
else:
    optimized = False


if optimized:
    if use_xla:
        tf_opt = tf.function(jit_compile=True)
    else:
        tf_opt = tf.function
else:
    tf_opt = lambda x: x




def log(inpt, name): #디버깅용 로그 함수 optimized==False일때만 입력 텐서의 최소값과 최대값을 출력함, 학습 과정 중에서 입력 데이터나 네트워크 출력을 확인하여 값이 발산하거나 NaN이 되는지 등을 점검함
    if optimized == False:
        print(name)
        print("### min %.2f max %.2f " % (np.amin(inpt), np.amax(inpt)))

def flexible_activation(x, activation): #지정된 문자열에 따라 다양한 활성화 함수를 적용하는 통합함수
    if activation == "swish":
        out = Activation(swish_activation)(x)
    elif activation == "sigmoid":
        out = Activation(activation="sigmoid")(x)
    elif activation == "tanh":
        out = Activation(activation="tanh")(x)
    elif activation == "elu":
        out = Activation(activation="elu")(x)
    elif activation == "selu":
        out = Activation(activation="selu")(x)
    elif activation == "gelu":
        out = keras.activations.gelu(x, approximate=True)
    return out

def singleLayer(x, n_units, initializer, activation): # 하나의 Dense layer을 만들고 지정된 활성화 함수를 적용하는 기본 구성 블록
    out = Dense(
        n_units,
        kernel_initializer=initializer,
        bias_initializer=initializer,
    )(x)
    out = flexible_activation(out, activation)
    return out

def grad_path(x, n_blocks, n_units, initializer, activation): #Gradient path라는 이름의 게이트 블록 구조
    U = singleLayer(x, n_units, initializer, activation)
    V = singleLayer(x, n_units, initializer, activation)
    H = singleLayer(x, n_units, initializer, activation)
    for i_block in range(n_blocks - 1):
        Z = singleLayer(H, n_units, initializer, activation)
        H = (1.0 - Z) * U + Z * V

    return H

def safe_save(model, weight_path, overwrite=False): #안전하게 모델 가중치를 저장하는 함수
    saved = False
    ntry = 0
    while not saved:
        try:
            model.save_weights(weight_path, overwrite=overwrite)
            saved = True
        except BlockingIOError:
            ntry += 1
        if ntry > 10000:
            sys.exit(f"ERROR: could not save {weight_path}")


class myNN(Model):
    def __init__(
        self,
        params,
        hidden_units_t=None,
        hidden_units_t_r=None,
        hidden_units_phie=None,
        hidden_units_phis_c=None,
        hidden_units_cs_a=None,
        hidden_units_cs_c=None,
        n_grad_path_layers=None,
        n_grad_path_units=None,
        alpha=[0, 0, 0, 0],
        batch_size_int=0,
        batch_size_bound=0,
        max_batch_size_data=0,
        batch_size_struct=64,
        n_batch=0,
        n_batch_lbfgs=0,
        nEpochs_start_lbfgs=10,
        hard_IC_timescale=np.float64(0.81),
        exponentialLimiter=np.float64(10.0),
        collocationMode="fixed",
        gradualTime_sgd=False,
        gradualTime_lbfgs=False,
        firstTime=np.float64(0.1),
        n_gradual_steps_lbfgs=None,
        gradualTimeMode_lbfgs=None,
        tmin_int_bound=np.float64(0.1),
        nEpochs=60,
        nEpochs_lbfgs=60,
        initialLossThreshold=np.float64(100),
        useLossThreshold=True,
        activation="tanh",
        linearizeJ=False,
        lbfgs=False,
        sgd=True,
        params_max=[],
        params_min=[],
        xDataList=[],
        x_params_dataList=[],
        yDataList=[],
        logLossFolder=None,
        modelFolder=None,
        local_utilFolder=None,
        verbose=False,
    ):
        Model.__init__(self) #Keras 기본 모델 초기화

        self.verbose = verbose #vprint 로깅 제어 플래그

        if optimized: #로그/csv 기록 주기
            self.freq = n_batch * 10
        else:
            self.freq = 1

        # 로스/모델 폴더 기본값 설정
        if logLossFolder is None:
            self.logLossFolder = "Log"
        else:
            self.logLossFolder = logLossFolder
        if modelFolder is None:
            self.modelFolder = "Model"
        else:
            self.modelFolder = modelFolder

        #입력된 설정값 저장
        self.params = params # 물리/도메인 파라미터 사전 저장
        self.local_utilFolder = local_utilFolder
        
        # --------------------------
        # (2) 네트워크 구조 하이퍼파라미터 기록
        # --------------------------    
        self.hidden_units_t = hidden_units_t
        self.hidden_units_t_r = hidden_units_t_r
        self.hidden_units_phie = hidden_units_phie
        self.hidden_units_phis_c = hidden_units_phis_c
        self.hidden_units_cs_a = hidden_units_cs_a
        self.hidden_units_cs_c = hidden_units_cs_c
        self.n_grad_path_layers = n_grad_path_layers
        self.n_grad_path_units = n_grad_path_units
        self.useLossThreshold = useLossThreshold
        
        # --------------------------
        # (3) 활성화 함수 선택/검증
        # --------------------------    
        if activation.lower() == "swish":
            self.activation = "swish"
        elif activation.lower() == "sigmoid":
            self.activation = "sigmoid"
        elif activation.lower() == "tanh":
            self.activation = "tanh"
        elif activation.lower() == "elu":
            self.activation = "elu"
        elif activation.lower() == "selu":
            self.activation = "selu"
        elif activation.lower() == "gelu":
            self.activation = "gelu"
        else:
            sys.exit("ABORTING: Activation %s unrecognized" % activation)
            
        # --------------------------
        # (4) 도메인/변수 인덱스, 초기 물성/스케일
        # --------------------------    
        self.tmin = np.float64(self.params["tmin"]) #시간 최소
        self.tmax = np.float64(self.params["tmax"]) #시간 최대
        self.rmin = np.float64(self.params["rmin"]) #반경 최소
        self.rmax_a = self.params["Rs_a"] #anode 입자 반경
        self.rmax_c = self.params["Rs_c"] #cathode 입자 반경
        
        # 입력/출력 텐서의 컬럼 인덱스 표준화
        self.ind_t = np.int32(0) #입력 내 t 위치
        self.ind_r = np.int32(1) #입력 내 r 위치
        self.ind_phie = np.int32(0) #출력벡터 내 φ_e 인덱스
        self.ind_phis_c = np.int32(1) #출력벡터 내 φ_s,c 인덱스
        self.ind_cs_offset = np.int32(2) #(옵션) 오프셋
        self.ind_cs_a = np.int32(2) #c_s,an 인덱스
        self.ind_cs_c = np.int32(3) #c_s,ca 인덱스

        #데이터 손실 전용 인덱스(입력 묶음 구조가 다름)
        self.ind_phie_data = np.int32(0)
        self.ind_phis_c_data = np.int32(1)
        self.ind_cs_offset_data = np.int32(2)
        self.ind_cs_a_data = np.int32(2)
        self.ind_cs_c_data = np.int32(3)

        #손실 가중치(각 항 비중)
        self.alpha = [np.float64(alphaEntry) for alphaEntry in alpha] #가중 손실용
        self.alpha_unweighted = [np.float64(1.0) for alphaEntry in alpha] #비가중 로깅용
        
        #기준값(스케일링/IC용)
        self.phis_a0 = np.float64(0.0) #anode 고체 전위 기준
        self.ce_0 = self.params["ce0"] #전해질 기준 농도
        self.cs_a0 = self.params["cs_a0"] #anode 고체 기준 농도
        self.cs_c0 = self.params["cs_c0"] #cathode 고체 기준 농도

        # 열화/유효 파라미터 인덱스 및 스케일 범위
        self.ind_deg_i0_a = np.int32(0) #anode 교환전류 밀도 스케일
        self.ind_deg_ds_c = np.int32(1) #cathode 확산계수 스케일
        self.ind_deg_i0_a_nn = max(self.ind_t, self.ind_r) + self.ind_deg_i0_a
        self.ind_deg_ds_c_nn = max(self.ind_t, self.ind_r) + self.ind_deg_ds_c
        self.dim_params = np.int32(2) #파라미터 차원
        self.params_min = params_min #파라미터 하한 리스트
        self.params_max = params_max #파라미터 상한 리스트
        self.resc_params = [ #(min+max)/2 기준값(무게중심) - 스케일 변환시 사용
            (min_val + max_val) / 2.0
            for (min_val, max_val) in zip(self.params_min, self.params_max)
        ]

        # --------------------------
        # (5) 학습 전략/커리큘럼/도메인 설정
        # --------------------------
        self.hard_IC_timescale = hard_IC_timescale #초기조건 강도
        self.exponentialLimiter = exponentialLimiter #잔차 제한 스케일
        self.collocationMode = collocationMode #fixed/random

        self.firstTime = np.float64(firstTime) #커리큘럼 시작 t 상한
        self.tmin_int_bound = np.float64(tmin_int_bound)
        self.dim_inpt = np.int32(2) #(t,r) 기본 2D 입력

        self.nEpochs = nEpochs #SGD epoch 수

        self.linearizeJ = linearizeJ #(옵션) 아코비안 선형화

        self.gradualTime_sgd = gradualTime_sgd #SGD 커리큘럼 플래그
        self.gradualTime_lbfgs = gradualTime_lbfgs #LBFGS 커리큘럼 플래그
        
        # 시간 점진 공개 지수 계산(SDG용)
        if self.gradualTime_sgd:
            self.firstTime = np.float64(firstTime)
            self.timeIncreaseExponent = -np.log(
                (self.firstTime - np.float64(self.params["tmin"]))
                / (
                    np.float64(self.params["tmax"])
                    - np.float64(self.params["tmin"])
                )
            )

        # --------------------------
        # (6) 배치/손실 임계값/데이터 모드 활성화
        # --------------------------
        self.n_batch = max(n_batch, 1) #최소 1 보장
        self.initialLossThreshold = initialLossThreshold

        # 각 항목 배치 크기/데이터 배치 상한
        self.batch_size_int = batch_size_int
        self.batch_size_bound = batch_size_bound
        self.max_batch_size_data = max_batch_size_data
        
        #데이터 손실 활성 조건: 데이터 존재 & alpha[2]>0 & max_batch_size_data>0
        if (
            not xDataList == []
            and alpha[2] > 1e-16
            and self.max_batch_size_data > 0
        ):
            # Data points
            for i in range(len(xDataList)):
                checkDataShape( #(X,P,Y) 일관성 검사
                    xDataList[i], x_params_dataList[i], yDataList[i]
                )
            # Complete dataset
            ndata = completeDataset(xDataList, x_params_dataList, yDataList) #길이 맞추기
            # Make tf datasets
            batch_size_data = min( #한 epoch에 소비할 데이터 수
                ndata // self.n_batch, self.max_batch_size_data
            )
            self.batch_size_data = batch_size_data
            self.new_nData = self.n_batch * self.batch_size_data
            self.vprint("new n data = ", self.new_nData)
            self.vprint("batch_size_data = ", self.batch_size_data)
        self.lbfgs = lbfgs

        # --------------------------
        # (7) 손실 항목 활성/비활성 결정
        # --------------------------
        #collocation point 설정
        n_int = n_batch * self.batch_size_int
        n_bound = n_batch * self.batch_size_bound
        tmin_int = self.tmin_int_bound
        tmin_bound = self.tmin_int_bound

        # figure out which loss to activate
        self.activeInt = True
        self.activeBound = True
        self.activeData = True
        
        #내부 손실 비활성 조건
        if self.batch_size_int == 0 or abs(self.alpha[0]) < 1e-12:
            self.vprint("INFO: INT loss is INACTIVE")
            self.activeInt = False
            n_int = n_batch
            self.batch_size_int = 1
        else:
            self.vprint("INFO: INT loss is ACTIVE")
            
        #경계 손실 비활성 조건
        if self.batch_size_bound == 0 or abs(self.alpha[1]) < 1e-12:
            self.vprint("INFO: BOUND loss is INACTIVE")
            self.activeBound = False
            n_bound = n_batch
            self.batch_size_bound = 1
        else:
            self.vprint("INFO: BOUND loss is ACTIVE")
            
        #데이터 손실 비활성 조건
        if (
            self.max_batch_size_data == 0
            or abs(self.alpha[2]) < 1e-12
            or xDataList == []
        ):
            self.vprint("INFO: DATA loss is INACTIVE")
            self.activeData = False
            n_data = n_batch
            self.batch_size_data = 1
        else:
            self.vprint("INFO: DATA loss is ACTIVE")
            
        # 정규화 손실 활성/비활성
        self.activeReg = True
        if len(self.alpha) > 3:
            if abs(self.alpha[3]) < 1e-12:
                self.vprint("INFO: REG loss is INACTIVE")
                self.activeReg = False
            else:
                self.vprint("INFO: REG loss is ACTIVE")
        else:
            self.activeReg = False

        #잔차 리스케일 계수 설정(항목별 스케일 정규화)
        self.setResidualRescaling()
            

        # --------------------------
        # (8) 콜로케이션 포인트 샘플링 (Interior)
        # --------------------------
        # Interior loss collocation points
        self.r_a_int = tf.random.uniform( # anode 입자 내부 r
            (n_int, 1),
            minval=self.rmin + np.float64(1e-12),
            maxval=self.rmax_a,
            dtype=tf.dtypes.float64,
        )
        self.r_c_int = tf.random.uniform( # cathode 입자 내부 r
            (n_int, 1),
            minval=self.rmin + np.float64(1e-12),
            maxval=self.rmax_c,
            dtype=tf.dtypes.float64,
        )
        self.r_maxa_int = self.rmax_a * tf.ones(
            (n_int, 1), dtype=tf.dtypes.float64
        ) #r=R_a
        self.r_maxc_int = self.rmax_c * tf.ones(
            (n_int, 1), dtype=tf.dtypes.float64
        ) #r=R_c
        if self.gradualTime_sgd:
            self.t_int = tf.random.uniform( #시간 샘플(커리큘럼이면 firstTime까지)
                (n_int, 1),
                minval=tmin_int,
                maxval=self.firstTime,
                dtype=tf.dtypes.float64,
            )
        else:
            self.t_int = tf.random.uniform(
                (n_int, 1),
                minval=tmin_int,
                maxval=self.tmax,
                dtype=tf.dtypes.float64,
            )
        # 열화 파라미터 샘플
        self.deg_i0_a_int = tf.random.uniform(
            (n_int, 1),
            minval=self.params["deg_i0_a_min_eff"],
            maxval=self.params["deg_i0_a_max_eff"],
            dtype=tf.dtypes.float64,
        )
        self.deg_ds_c_int = tf.random.uniform(
            (n_int, 1),
            minval=self.params["deg_ds_c_min_eff"],
            maxval=self.params["deg_ds_c_max_eff"],
            dtype=tf.dtypes.float64,
        )
        # 인덱싱/묶음 구성
        self.ind_int_col_t = np.int32(0)
        self.ind_int_col_r_a = np.int32(1)
        self.ind_int_col_r_c = np.int32(2)
        self.ind_int_col_r_maxa = np.int32(3)
        self.ind_int_col_r_maxc = np.int32(4)
        self.int_col_pts = [
            self.t_int,
            self.r_a_int,
            self.r_c_int,
            self.r_maxa_int,
            self.r_maxc_int,
        ]
        self.ind_int_col_params_deg_i0_a = np.int32(0)
        self.ind_int_col_params_deg_ds_c = np.int32(1)
        self.int_col_params = [
            self.deg_i0_a_int,
            self.deg_ds_c_int,
        ]

        # -----------------------
        # (9) 콜로케이션 포인트 샘플링 (Boundary)
        # -----------------------
        self.r_min_bound = tf.zeros((n_bound, 1), dtype=tf.dtypes.float64) #r=0
        self.r_maxa_bound = self.rmax_a * tf.ones( #r=R_a
            (n_bound, 1), dtype=tf.dtypes.float64
        )
        self.r_maxc_bound = self.rmax_c * tf.ones( #r=R_c
            (n_bound, 1), dtype=tf.dtypes.float64
        )
        #경계에서도 열화 파라미터 샘플
        self.deg_i0_a_bound = tf.random.uniform(
            (n_bound, 1),
            minval=self.params["deg_i0_a_min_eff"],
            maxval=self.params["deg_i0_a_max_eff"],
            dtype=tf.dtypes.float64,
        )
        self.deg_ds_c_bound = tf.random.uniform(
            (n_bound, 1),
            minval=self.params["deg_ds_c_min_eff"],
            maxval=self.params["deg_ds_c_max_eff"],
            dtype=tf.dtypes.float64,
        )
        if self.gradualTime_sgd:
            self.t_bound = tf.random.uniform(
                (n_bound, 1),
                minval=tmin_bound,
                maxval=self.firstTime,
                dtype=tf.dtypes.float64,
            )
        else:
            self.t_bound = tf.random.uniform(
                (n_bound, 1),
                minval=tmin_bound,
                maxval=self.tmax,
                dtype=tf.dtypes.float64,
            )

        # 인덱싱/묶음 구성
        self.ind_bound_col_t = np.int32(0)
        self.ind_bound_col_r_min = np.int32(1)
        self.ind_bound_col_r_maxa = np.int32(2)
        self.ind_bound_col_r_maxc = np.int32(3)
        self.bound_col_pts = [
            self.t_bound,
            self.r_min_bound,
            self.r_maxa_bound,
            self.r_maxc_bound,
        ]
        self.ind_bound_col_params_deg_i0_a = np.int32(0)
        self.ind_bound_col_params_deg_ds_c = np.int32(1)
        self.bound_col_params = [
            self.deg_i0_a_bound,
            self.deg_ds_c_bound,
        ]

        # -----------------------
        # (11) 실제 네트워크 구성 (3가지 모드 중 하나 선택)
        # -----------------------
        if (
            not self.n_grad_path_layers is None
            and not self.n_grad_path_layers == 0
        ):
            self.makeGradPathModel() # 경로 혼합형 헤드 구조
        elif not self.hidden_units_t is None:
            self.makeMergedModel() # 공유 표현(tmp_t / tmp_t_r) 뒤에 헤드 분기
        else:
            self.makeSplitModel() # 완전 분리형 헤드(각자 입력 가공)

        # -----------------------
        # (12) 파라미터 수 로깅
        # -----------------------
        n_trainable_par = np.sum(
            [np.prod(v._shape) for v in self.model.trainable_variables]
        )
        self.vprint("Num trainable param = ", n_trainable_par)
        self.n_trainable_par = n_trainable_par

        # -----------------------
        # (13) 데이터 손실용 텐서 슬라이스 준비
        # -----------------------
        if self.activeData:
            # 한 epoch에 쓰일 길이(new_nData)만큼 잘라서 고정
            self.xDataList_full = [
                xData[: self.new_nData] for xData in xDataList
            ]
            self.x_params_dataList_full = [
                x_params_data[: self.new_nData]
                for x_params_data in x_params_dataList
            ]
            self.yDataList_full = [
                yData[: self.new_nData] for yData in yDataList
            ]

            ndata_orig = xDataList[0].shape[0]
            if self.new_nData < ndata_orig:
                print(
                    "WARNING: Only %.2f percent of the data will be read"
                    % (100 * self.new_nData / ndata_orig)
                )
                print(
                    "Adjust N_BATCH and MAX_BATCH_SIZE_DATA to accommodate %d datapoints"
                    % ndata_orig
                )
        else:
            # 데이터 비활성일 때도 손실 루틴이 돌아가도록 더미 제로 텐서 준비
            self.new_nData = self.n_batch
            self.xDataList_full = [
                (
                    np.zeros((self.n_batch, self.dim_inpt)).astype("float64")
                    if i in [self.ind_cs_a_data, self.ind_cs_c_data]
                    else np.zeros((self.n_batch, self.dim_inpt - 1)).astype(
                        "float64"
                    )
                )
                for i in range(self.n_data_terms)
            ]
            self.x_params_dataList_full = [
                np.zeros((self.n_batch, self.dim_params)).astype("float64")
                for _ in range(self.n_data_terms)
            ]
            self.yDataList_full = [
                np.zeros((self.n_batch, 1)).astype("float64")
                for _ in range(self.n_data_terms)
            ]

        # -----------------------
        # (14) LBFGS 준비(평탄화 메타, 커리큘럼 스케줄 등)
        # -----------------------
        self.n_batch_lbfgs = max(n_batch_lbfgs, 1)
        if self.n_batch_lbfgs > self.n_batch:
            sys.exit("ERROR: n_batch LBFGS must be smaller or equal to SGD's")
        if self.n_batch % self.n_batch_lbfgs > 0:
            sys.exit("ERROR: n_batch SGD must be divisible by LBFGS's")
        # LBFGS에서 사용할 배치 크기 재산정(전체 스텝 일정하게 맞춤)
        self.batch_size_int_lbfgs = int(self.batch_size_int * self.n_batch / self.n_batch_lbfgs)
        self.batch_size_bound_lbfgs = int(self.batch_size_bound * self.n_batch / self.n_batch_lbfgs)
        self.batch_size_data_lbfgs = int(self.batch_size_data * self.n_batch / self.n_batch_lbfgs)
        self.batch_size_reg_lbfgs = 0
        if self.lbfgs:
            self.nEpochs_lbfgs = nEpochs_lbfgs
            if self.gradualTime_lbfgs:
                # LBFGS 커리큘럼 스케줄 구성(선형/지수)
                self.firstTime = np.float64(firstTime)
                self.n_gradual_steps_lbfgs = int(n_gradual_steps_lbfgs)
                self.nEp_per_gradual_step = self.nEpochs_lbfgs // (2 * self.n_gradual_steps_lbfgs)
                self.gradualTimeMode_lbfgs = gradualTimeMode_lbfgs
                self.gradualTimeSchedule_lbfgs = []
                if self.gradualTimeMode_lbfgs.lower() == "linear":
                    for istep_lbfgs in range(self.n_gradual_steps_lbfgs):
                        stepTime = (self.params["tmax"] - self.firstTime) / (self.n_gradual_steps_lbfgs)
                        np.float64(istep_lbfgs) * +self.firstTime
                        new_time_lbfgs = (np.float64(istep_lbfgs) * stepTime + self.firstTime)
                        new_time_lbfgs = min(new_time_lbfgs, self.params["tmax"])
                        self.gradualTimeSchedule_lbfgs.append(new_time_lbfgs)
                elif self.gradualTimeMode_lbfgs.lower() == "exponential":
                    constantExp_lbfgs = -np.float64(1.0)
                    timeExponent_lbfgs = np.log(self.params["tmax"]- self.firstTime- constantExp_lbfgs) / np.float64(self.n_gradual_steps_lbfgs)
                    for istep_lbfgs in range(self.n_gradual_steps_lbfgs):
                        new_time_lbfgs = (constantExp_lbfgs+ np.exp(timeExponent_lbfgs * istep_lbfgs)+ self.firstTime)
                        new_time_lbfgs = min(new_time_lbfgs, self.params["tmax"])
                        self.gradualTimeSchedule_lbfgs.append(new_time_lbfgs)

            # LBFGS 워밍업 반복 추가(헤시안 안정화)
            self.nEpochs_start_lbfgs = nEpochs_start_lbfgs
            # Do nEpochs_start_lbfgs iterations at first to make sure the Hessian is correctly computed
            self.nEpochs_lbfgs += self.nEpochs_start_lbfgs
            if self.nEpochs_lbfgs <= self.nEpochs_start_lbfgs:
                self.lbfgs = False
                print(
                    "WARNING: Will not use LBFGS based on number of epoch specified"
                )
            else:
                self.vprint("n_batch_lbfgs = ", self.n_batch_lbfgs)
                self.vprint("n_epoch_lbfgs = ", self.nEpochs_lbfgs)
            # LBFGS 가중치 평탄화/복원용 메타데이터 준비
            self.trueLayers = []
            self.sizes_w = []
            self.sizes_b = []
            for ilayer, layer in enumerate(self.model.layers[0:]):
                weights_biases = layer.get_weights()
                if len(weights_biases) == 0:
                    pass
                else:
                    self.trueLayers.append(ilayer)
                    self.sizes_w.append(len(weights_biases[0].flatten()))
                    self.sizes_b.append(len(weights_biases[1].flatten()))
        self.sgd = sgd
        if self.nEpochs <= 0:
            self.sgd = False
            print(
                "WARNING: Will not use SGD based on number of epoch specified"
            )
        else:
            self.vprint("n_batch_sgd = ", self.n_batch)
            self.vprint("n_epoch_sgd = ", self.nEpochs)

        # Make model configuration
        self.config = {}
        self.config["hidden_units_t"] = self.hidden_units_t
        self.config["hidden_units_t_r"] = self.hidden_units_t_r
        self.config["hidden_units_phie"] = self.hidden_units_phie
        self.config["hidden_units_phis_c"] = self.hidden_units_phis_c
        self.config["hidden_units_cs_a"] = self.hidden_units_cs_a
        self.config["hidden_units_cs_c"] = self.hidden_units_cs_c
        self.config["n_grad_path_layers"] = self.n_grad_path_layers
        self.config["n_grad_path_units"] = self.n_grad_path_units
        self.config["hard_IC_timescale"] = self.hard_IC_timescale
        self.config["exponentialLimiter"] = self.exponentialLimiter
        self.config["linearizeJ"] = self.linearizeJ
        self.config["activation"] = self.activation
        self.config["activeInt"] = self.activeInt
        self.config["activeBound"] = self.activeBound
        self.config["activeData"] = self.activeData
        self.config["params_min"] = self.params_min
        self.config["params_max"] = self.params_max
        self.config["local_utilFolder"] = self.local_utilFolder

    def vprint(self, *kwargs):
        if self.verbose:
            print(*kwargs)

    def makeSplitModel(self):
        self.vprint("INFO: MAKING SPLIT MODEL")

        # inputs
        input_t = Input(shape=(1,), name="input_t")
        input_r = Input(shape=(1,), name="input_r")
        input_deg_i0_a = Input(shape=(1,), name="input_deg_i0_a")
        input_deg_ds_c = Input(shape=(1,), name="input_deg_ds_c")
        input_t_par = concatenate(
            [input_t, input_deg_i0_a, input_deg_ds_c], name="input_t_par"
        )
        
        initializer = "he_normal"

        # phie
        tmp_phie = input_t_par
        for unit in self.hidden_units_phie:
            tmp_phie = singleLayer(
                tmp_phie, unit, initializer, self.activation
            )
        output_phie = Dense(
            1,
            activation="linear",
            name="phie",
            kernel_initializer=initializer,
            bias_initializer=initializer,
        )(tmp_phie)

        # phis_c
        tmp_phis_c = input_t_par
        for unit in self.hidden_units_phis_c:
            tmp_phis_c = singleLayer(
                tmp_phis_c, unit, initializer, self.activation
            )

        output_phis_c = Dense(
            1,
            activation="linear",
            name="phis_c",
            kernel_initializer=initializer,
            bias_initializer=initializer,
        )(tmp_phis_c)

        # cs_a
        tmp_cs_a = concatenate([input_t_par, input_r], name="input_cs_a")
        for unit in self.hidden_units_cs_a:
            tmp_cs_a = singleLayer(
                tmp_cs_a, unit, initializer, self.activation
            )
        output_cs_a = Dense(
            1,
            activation="linear",
            name="cs_a",
            kernel_initializer=initializer,
            bias_constraint=max_norm(0),
        )(tmp_cs_a)

        # cs_c
        tmp_cs_c = concatenate([input_t_par, input_r], name="input_cs_c")
        for unit in self.hidden_units_cs_c:
            tmp_cs_c = singleLayer(
                tmp_cs_c, unit, initializer, self.activation
            )
        output_cs_c = Dense(
            1,
            activation="linear",
            name="cs_c",
            kernel_initializer=initializer,
            bias_constraint=max_norm(0),
        )(tmp_cs_c)

        self.model = Model(
            [input_t, input_r, input_deg_i0_a, input_deg_ds_c],
            [
                output_phie,
                output_phis_c,
                output_cs_a,
                output_cs_c,
            ],
        )

    def makeMergedModel(self):
        self.vprint("INFO: MAKING MERGED MODEL")

        # inputs
        input_t = Input(shape=(1,), name="input_t")
        input_r = Input(shape=(1,), name="input_r")
        input_deg_i0_a = Input(shape=(1,), name="input_deg_i0_a")
        input_deg_ds_c = Input(shape=(1,), name="input_deg_ds_c")
        input_t_par = concatenate(
            [input_t, input_deg_i0_a, input_deg_ds_c], name="input_t_par"
        )

        initializer = "he_normal"

        # t domain
        tmp_t = input_t_par
        for unit in self.hidden_units_t:
            tmp_t = singleLayer(tmp_t, unit, initializer, self.activation)

        # t_r domain
        tmp_t_r = concatenate([tmp_t, input_r], name="input_t_r")
        for unit in self.hidden_units_t_r:
            tmp_t_r = singleLayer(tmp_t_r, unit, initializer, self.activation)

        # phie
        tmp_phie = tmp_t
        for unit in self.hidden_units_phie:
            tmp_phie = singleLayer(
                tmp_phie, unit, initializer, self.activation
            )

        last_unit = self.hidden_units_t[-1]
        if len(self.hidden_units_phie) > 0:
            last_unit = self.hidden_units_phie[-1]
        output_phie = Dense(
            1,
            activation="linear",
            name="phie",
            kernel_initializer=initializer,
            bias_initializer=initializer,
        )(tmp_phie)

        # phis_c
        tmp_phis_c = tmp_t
        for unit in self.hidden_units_phis_c:
            tmp_phis_c = singleLayer(
                tmp_phis_c, unit, initializer, self.activation
            )

        last_unit = self.hidden_units_t[-1]
        if len(self.hidden_units_phis_c) > 0:
            last_unit = self.hidden_units_phis_c[-1]
        output_phis_c = Dense(
            1,
            activation="linear",
            name="phis_c",
            kernel_initializer=initializer,
            bias_initializer=initializer,
        )(tmp_phis_c)

        # cs_a
        tmp_cs_a = tmp_t_r
        for unit in self.hidden_units_cs_a:
            tmp_cs_a = singleLayer(
                tmp_cs_a, unit, initializer, self.activation
            )

        last_unit = self.hidden_units_t_r[-1]
        if len(self.hidden_units_cs_a) > 0:
            last_unit = self.hidden_units_cs_a[-1]
        output_cs_a = Dense(
            1,
            activation="linear",
            name="cs_a",
            kernel_initializer=initializer,
            bias_constraint=max_norm(0),
        )(tmp_cs_a)

        # cs_c
        tmp_cs_c = tmp_t_r
        for unit in self.hidden_units_cs_c:
            tmp_cs_c = singleLayer(
                tmp_cs_c, unit, initializer, self.activation
            )

        last_unit = self.hidden_units_t_r[-1]
        if len(self.hidden_units_cs_c) > 0:
            last_unit = self.hidden_units_cs_c[-1]
        output_cs_c = Dense(
            1,
            activation="linear",
            name="cs_c",
            kernel_initializer=initializer,
            bias_constraint=max_norm(0),
        )(tmp_cs_c)

        self.model = Model(
            [input_t, input_r, input_deg_i0_a, input_deg_ds_c],
            [
                output_phie,
                output_phis_c,
                output_cs_a,
                output_cs_c,
            ],
        )

    def makeGradPathModel(self):
        self.vprint("INFO: MAKING PATHOLOGY GRADIENT MODEL")

        # inputs
        input_t = Input(shape=(1,), name="input_t")
        input_r = Input(shape=(1,), name="input_r")
        input_deg_i0_a = Input(shape=(1,), name="input_deg_i0_a")
        input_deg_ds_c = Input(shape=(1,), name="input_deg_ds_c")
        input_t_par = concatenate(
            [input_t, input_deg_i0_a, input_deg_ds_c], name="input_t_par"
        )

        initializer = "he_normal"

        # t domain
        tmp_t = input_t_par
        for unit in self.hidden_units_t:
            tmp_t = singleLayer(tmp_t, unit, initializer, self.activation)

        # t_r domain
        tmp_t_r = concatenate([tmp_t, input_r], name="input_t_r")
        for unit in self.hidden_units_t_r:
            tmp_t_r = singleLayer(tmp_t_r, unit, initializer, self.activation)

        # phie
        tmp_phie = tmp_t
        tmp_phie = grad_path(
            tmp_phie,
            self.n_grad_path_layers,
            self.n_grad_path_units,
            initializer,
            self.activation,
        )
        output_phie = Dense(
            1,
            activation="linear",
            name="phie",
            kernel_initializer=initializer,
            bias_initializer=initializer,
        )(tmp_phie)

        # phis_c
        tmp_phis_c = tmp_t
        tmp_phis_c = grad_path(
            tmp_phis_c,
            self.n_grad_path_layers,
            self.n_grad_path_units,
            initializer,
            self.activation,
        )
        output_phis_c = Dense(
            1,
            activation="linear",
            name="phis_c",
            kernel_initializer=initializer,
            bias_initializer=initializer,
        )(tmp_phis_c)

        # cs_a
        tmp_cs_a = tmp_t_r
        tmp_cs_a = grad_path(
            tmp_cs_a,
            self.n_grad_path_layers,
            self.n_grad_path_units,
            initializer,
            self.activation,
        )
        output_cs_a = Dense(
            1,
            activation="linear",
            name="cs_a",
            kernel_initializer=initializer,
            bias_initializer=initializer,
            bias_constraint=max_norm(0),
        )(tmp_cs_a)

        # cs_c
        tmp_cs_c = tmp_t_r
        tmp_cs_c = grad_path(
            tmp_cs_c,
            self.n_grad_path_layers,
            self.n_grad_path_units,
            initializer,
            self.activation,
        )
        output_cs_c = Dense(
            1,
            activation="linear",
            name="cs_c",
            kernel_initializer=initializer,
            bias_initializer=initializer,
            bias_constraint=max_norm(0),
        )(tmp_cs_c)

        self.model = Model(
            [input_t, input_r, input_deg_i0_a, input_deg_ds_c],
            [
                output_phie,
                output_phis_c,
                output_cs_a,
                output_cs_c,
            ],
        )

    def loadCol(
        self,
        int_tcol=None,
        int_rcol_a=None,
        int_rcol_c=None,
        int_rcol_maxa=None,
        int_rcol_maxc=None,
        int_weights=None,
        bound_tcol=None,
        bound_rcol_min=None,
        bound_rcol_maxa=None,
        bound_rcol_maxc=None,
        bound_weights=None,
        data_weights=None,
    ):
        raise NotImplementedError
        if self.gradualTime_sgd:
            print("WARNING: Do not load col if you are in gradual time mode")
            print("WARNING: Will not load weights")
            return
        if self.collocationMode == "random":
            print(
                "WARNING: Do not load col if you are in random collocation mode"
            )
            print("WARNING: Will not load weights")
            return
        if self.activeInt:
            self.t_int = tf.convert_to_tensor(int_tcol, dtype=tf.float64)
            self.r_a_int = tf.convert_to_tensor(int_rcol_a, dtype=tf.float64)
            self.r_c_int = tf.convert_to_tensor(int_rcol_c, dtype=tf.float64)
            self.r_maxa_int = tf.convert_to_tensor(
                int_rcol_maxa, dtype=tf.float64
            )
            self.r_maxc_int = tf.convert_to_tensor(
                int_rcol_maxc, dtype=tf.float64
            )
            self.int_col_pts = [
                self.t_int,
                self.r_a_int,
                self.r_c_int,
                self.r_maxa_int,
                self.r_maxc_int,
            ]

        if self.activeBound:
            self.t_bound = tf.convert_to_tensor(bound_tcol, dtype=tf.float64)
            self.r_min_bound = tf.convert_to_tensor(
                bound_rcol_min, dtype=tf.float64
            )
            self.r_maxa_bound = tf.convert_to_tensor(
                bound_rcol_maxa, dtype=tf.float64
            )
            self.r_maxc_bound = tf.convert_to_tensor(
                bound_rcol_maxc, dtype=tf.float64
            )
            self.bound_col_pts = [
                self.t_bound,
                self.r_min_bound,
                self.r_maxa_bound,
                self.r_maxc_bound,
            ]

    def set_weights(self, w, sizes_w, sizes_b):
        for i, ind_layer in enumerate(self.trueLayers):
            layer = self.model.layers[ind_layer]
            weights_biases = layer.get_weights()
            shapeW = tf.shape(weights_biases[0])
            shapeB = tf.shape(weights_biases[1])
            start_weights = sum(sizes_w[:i]) + sum(sizes_b[:i])
            end_weights = sum(sizes_w[: i + 1]) + sum(sizes_b[:i])
            weights = w[start_weights:end_weights]
            w_div = int(sizes_w[i] / sizes_b[i])
            weights = tf.reshape(weights, [w_div, sizes_b[i]])
            biases = w[end_weights : end_weights + sizes_b[i]]
            weights_biases = [
                tf.reshape(weights, shapeW),
                tf.reshape(biases, shapeB),
            ]
            layer.set_weights(weights_biases)

    def get_weights(self, model):
        w = []
        for ilayer, layer in enumerate(model.layers[0:]):
            weights_biases = layer.get_weights()
            if len(weights_biases) == 0:
                pass
            else:
                weights = weights_biases[0].flatten()
                biases = weights_biases[1].flatten()
                w.extend(weights)
                w.extend(biases)

        w = tf.convert_to_tensor(w)
        return w

    from _rescale import (
        fix_param,
        get_phie0,
        get_phis_c0,
        rescale_param,
        rescaleCs_a,
        rescaleCs_c,
        rescalePhie,
        rescalePhis_c,
        unrescale_param,
    )

    def stretchT(self, t, tmin, tmax, tminp, tmaxp):
        return (t - tmin) * (tmaxp - tminp) / (tmax - tmin) + tminp

    @conditional_decorator(tf.function, optimized)
    def train_step(
        self,
        int_col_pts=None,
        int_col_params=None,
        bound_col_pts=None,
        bound_col_params=None,
        x_batch_trainList=None,
        x_cs_batch_trainList=None,
        x_params_batch_trainList=None,
        y_batch_trainList=None,
        tmax=None,
        gradient_threshold=None,
    ):
        with tf.GradientTape(persistent=True) as tape:
            # get data loss
            interiorTerms = self.interior_loss(
                int_col_pts, int_col_params, tmax
            )
            boundaryTerms = self.boundary_loss(
                bound_col_pts, bound_col_params, tmax
            )
            dataTerms = self.data_loss(
                x_batch_trainList,
                x_cs_batch_trainList,
                x_params_batch_trainList,
                y_batch_trainList,
            )
            # Rescale residuals
            interiorTerms_rescaled = [
                interiorTerm[0] * resc
                for (interiorTerm, resc) in zip(
                    interiorTerms, self.interiorTerms_rescale
                )
            ]
            boundaryTerms_rescaled = [
                boundaryTerm[0] * resc
                for (boundaryTerm, resc) in zip(
                    boundaryTerms, self.boundaryTerms_rescale
                )
            ]
            dataTerms_rescaled = [
                dataTerm[0] * resc
                for (dataTerm, resc) in zip(dataTerms, self.dataTerms_rescale)
            ]
            regularizationTerms = self.regularization_loss(None, tmax)
            regularizationTerms_rescaled = [
                regularizationTerm[0] * resc
                for (regularizationTerm, resc) in zip(
                    regularizationTerms, self.regTerms_rescale
                )
            ]
            (
                loss_value,
                int_loss,
                bound_loss,
                data_loss,
                reg_loss,
            ) = loss_fn(
                interiorTerms_rescaled,
                boundaryTerms_rescaled,
                dataTerms_rescaled,
                regularizationTerms_rescaled,
                alpha=self.alpha,
            )
        grads_model = tape.gradient(loss_value, self.model.trainable_weights)
        if gradient_threshold is not None:
            grads_model, glob_norm = tf.clip_by_global_norm(
                grads_model, gradient_threshold
            )

        return (
            loss_value,
            int_loss / (loss_value),
            bound_loss / (loss_value),
            data_loss / (loss_value),
            reg_loss / (loss_value),
            interiorTerms_rescaled,
            boundaryTerms_rescaled,
            dataTerms_rescaled,
            regularizationTerms_rescaled,
            grads_model,
        )

    @conditional_decorator(tf_opt, optimized)
    def applyGrad(self, grads_model):
        self.dsOptimizerModel.apply_gradients(
            zip(grads_model, self.model.trainable_weights)
        )

    from _losses import (
        boundary_loss,
        data_loss,
        get_loss_and_flat_grad,
        get_unweighted_loss,
        interior_loss,
        setResidualRescaling,
        regularization_loss,
    )
    from dataTools import check_loss_dim

    def runLBFGS(
        self,
        tmax,
        nIter,
        epochDoneLBFGS,
        epochDoneSGD,
        bestLoss,
        learningRateLBFGS,
        gradient_threshold=None,
    ):
        loss_and_flat_grad = self.get_loss_and_flat_grad(
            self.int_col_pts,
            self.int_col_params,
            self.bound_col_pts,
            self.bound_col_params,
            [],
            [],
            [tf.convert_to_tensor(x) for x in self.xDataList_full],
            [tf.convert_to_tensor(x) for x in self.x_params_dataList_full],
            [tf.convert_to_tensor(y) for y in self.yDataList_full],
            self.n_batch_lbfgs,
            tmax=tmax,
            gradient_threshold=gradient_threshold,
        )

        _, _, _, bestLoss = lbfgs(
            loss_and_flat_grad,
            self.get_weights(self.model),
            Struct(),
            model=self.model,
            bestLoss=bestLoss,
            modelFolder=self.modelFolder,
            maxIter=nIter,
            learningRate=learningRateLBFGS,
            logLossFolder=self.logLossFolder,
            nEpochDoneLBFGS=epochDoneLBFGS,
            nEpochDoneSGD=epochDoneSGD,
            nBatchSGD=self.n_batch,
            nEpochs_start_lbfgs=self.nEpochs_start_lbfgs,
        )

        return bestLoss

    def train( #main.py에서 받아드린 파라미터들을 가지고 학습 파라미터로 설정하는 부분
        self,
        learningRateModel,
        lrSchedulerModel,
        learningRateLBFGS=None,
        inner_epochs=None,
        gradient_threshold=None,
    ):
        if gradient_threshold is not None:
            print(f"INFO: clipping gradients at {gradient_threshold:.2g}")
        # Make sure the control file for learning rate is consistent with main.py, at least at first
        self.prepareLog() # Log 저장 폴더 생성
        self.initLearningRateControl(learningRateModel) # 초기 손실값 설정
        bestLoss = None
        # Make sure the control file for loss threshold is consistent with main.py, at least at first
        self.initLossThresholdControl(self.initialLossThreshold) # 손실 임계값 설정

        # 텐서 슬라이스로 만든 후 미니배치 사이즈로 묶음
        train_dataset_phie = tf.data.Dataset.from_tensor_slices(
            (
                np.reshape(
                    self.xDataList_full[self.ind_phie_data],
                    (self.new_nData, self.dim_inpt - 1),
                ),
                np.reshape(
                    self.x_params_dataList_full[self.ind_phie_data],
                    (self.new_nData, self.dim_params),
                ),
                np.reshape(
                    self.yDataList_full[self.ind_phie_data],
                    (self.new_nData, 1),
                ),
            )
        ).batch(self.batch_size_data)
        train_dataset_phis_c = tf.data.Dataset.from_tensor_slices(
            (
                np.reshape(
                    self.xDataList_full[self.ind_phis_c_data],
                    (self.new_nData, self.dim_inpt - 1),
                ),
                np.reshape(
                    self.x_params_dataList_full[self.ind_phis_c_data],
                    (self.new_nData, self.dim_params),
                ),
                np.reshape(
                    self.yDataList_full[self.ind_phis_c_data],
                    (self.new_nData, 1),
                ),
            )
        ).batch(self.batch_size_data)
        train_dataset_cs_a = tf.data.Dataset.from_tensor_slices(
            (
                np.reshape(
                    self.xDataList_full[self.ind_cs_a_data],
                    (self.new_nData, self.dim_inpt),
                ),
                np.reshape(
                    self.x_params_dataList_full[self.ind_cs_a_data],
                    (self.new_nData, self.dim_params),
                ),
                np.reshape(
                    self.yDataList_full[self.ind_cs_a_data],
                    (self.new_nData, 1),
                ),
            )
        ).batch(self.batch_size_data)
        train_dataset_cs_c = tf.data.Dataset.from_tensor_slices(
            (
                np.reshape(
                    self.xDataList_full[self.ind_cs_c_data],
                    (self.new_nData, self.dim_inpt),
                ),
                np.reshape(
                    self.x_params_dataList_full[self.ind_cs_c_data],
                    (self.new_nData, self.dim_params),
                ),
                np.reshape(
                    self.yDataList_full[self.ind_cs_c_data],
                    (self.new_nData, 1),
                ),
            )
        ).batch(self.batch_size_data)

        # INTERIOR
        train_dataset_t_int = tf.data.Dataset.from_tensor_slices(
            self.t_int
        ).batch(self.batch_size_int)
        train_dataset_r_a_int = tf.data.Dataset.from_tensor_slices(
            self.r_a_int
        ).batch(self.batch_size_int)
        train_dataset_r_c_int = tf.data.Dataset.from_tensor_slices(
            self.r_c_int
        ).batch(self.batch_size_int)
        train_dataset_r_maxa_int = tf.data.Dataset.from_tensor_slices(
            self.r_maxa_int
        ).batch(self.batch_size_int)
        train_dataset_r_maxc_int = tf.data.Dataset.from_tensor_slices(
            self.r_maxc_int
        ).batch(self.batch_size_int)

        train_dataset_deg_i0_a_int = tf.data.Dataset.from_tensor_slices(
            self.deg_i0_a_int
        ).batch(self.batch_size_int)
        train_dataset_deg_ds_c_int = tf.data.Dataset.from_tensor_slices(
            self.deg_ds_c_int
        ).batch(self.batch_size_int)

        # BOUNDARY
        train_dataset_t_bound = tf.data.Dataset.from_tensor_slices(
            self.t_bound
        ).batch(self.batch_size_bound)
        train_dataset_r_min_bound = tf.data.Dataset.from_tensor_slices(
            self.r_min_bound
        ).batch(self.batch_size_bound)
        train_dataset_r_maxa_bound = tf.data.Dataset.from_tensor_slices(
            self.r_maxa_bound
        ).batch(self.batch_size_bound)
        train_dataset_r_maxc_bound = tf.data.Dataset.from_tensor_slices(
            self.r_maxc_bound
        ).batch(self.batch_size_bound)

        train_dataset_deg_i0_a_bound = tf.data.Dataset.from_tensor_slices(
            self.deg_i0_a_bound
        ).batch(self.batch_size_bound)
        train_dataset_deg_ds_c_bound = tf.data.Dataset.from_tensor_slices(
            self.deg_ds_c_bound
        ).batch(self.batch_size_bound)

        # learningRateModel로 Adam 학습률을 조절함
        lr_m = learningRateModel
        self.dsOptimizerModel = optimizers.Adam(learning_rate=lr_m)
        # Loss threshold를 설정함
        lt = self.initialLossThreshold

        # Collocation Log
        print("Using collocation points: " + self.collocationMode)

        # Train
        print_progress_bar(
            0,
            self.nEpochs,
            prefix="Loss=%s  Epoch= %d / %d " % ("?", 0, self.nEpochs),
            suffix="Complete",
            length=20,
        )
        true_epoch_num = 0
        self.printed_start_SA = False

        self.run_SGD = True
        self.run_LBFGS = False

        for epoch in range(self.nEpochs):
            if epoch > 0:
                old_mse_loss = train_mse_loss
                old_mse_unweighted_loss = train_mse_unweighted_loss
            train_mse_loss = 0
            train_mse_unweighted_loss = 0
            time_per_step = 0
            self.lr_m_epoch_start = lr_m
            if self.useLossThreshold: #useLossThreshold가 켜져 있으면 epoch 시작 시점의 손실 입계값을 lr_m_epoch_start에 기록함
                self.lt_epoch_start = lt
            if self.gradualTime_sgd: #학습 초반에 짧은 시간만 모델이 보게 하여 문제를 단순화함, 안정적으로 수렴하면 시간 도메인을 점차 확대시킴
                if self.nEpochs > 3:
                    new_tmax = (
                        (
                            np.float64(self.params["tmax"])
                            - np.float64(self.params["tmin"])
                        )
                        * np.float64(
                            np.exp(
                                self.timeIncreaseExponent
                                * ((epoch) / (self.nEpochs // 2 - 1) - 1)
                            )
                        )
                    ) + np.float64(self.params["tmin"])
                    new_tmax = min(new_tmax, self.params["tmax"])
                else:
                    new_tmax = self.params["tmax"]
                if abs(new_tmax - self.params["tmax"]) > 1e-12:
                    print("")
                    print("tmax = ", new_tmax)
                    print("")
            else:
                new_tmax = None

            currentEpoch_it = 0
            loss_increase_occurence = 0
            while True:
                currentEpoch_it += 1
                tot_grad_int = []
                tot_grad_bound = []
                tot_grad_data = []

                for step, (
                    t_int_col_pts,
                    r_a_int_col_pts,
                    r_c_int_col_pts,
                    r_maxa_int_col_pts,
                    r_maxc_int_col_pts,
                    deg_i0_a_int_col_params,
                    deg_ds_c_int_col_params,
                    t_bound_col_pts,
                    r_min_bound_col_pts,
                    r_maxa_bound_col_pts,
                    r_maxc_bound_col_pts,
                    deg_i0_a_bound_col_params,
                    deg_ds_c_bound_col_params,
                    (
                        x_batch_train_phie,
                        x_params_batch_train_phie,
                        y_batch_train_phie,
                    ),
                    (
                        x_batch_train_phis_c,
                        x_params_batch_train_phis_c,
                        y_batch_train_phis_c,
                    ),
                    (
                        x_batch_train_cs_a,
                        x_params_batch_train_cs_a,
                        y_batch_train_cs_a,
                    ),
                    (
                        x_batch_train_cs_c,
                        x_params_batch_train_cs_c,
                        y_batch_train_cs_c,
                    ),
                ) in enumerate(
                    zip( #interior/boundary용 collocation 배치들과 데이터 손실용 4개의 배치를 동일한 step 인덱스로 동시에 가져옴
                        train_dataset_t_int,
                        train_dataset_r_a_int,
                        train_dataset_r_c_int,
                        train_dataset_r_maxa_int,
                        train_dataset_r_maxc_int,
                        train_dataset_deg_i0_a_int,
                        train_dataset_deg_ds_c_int,
                        train_dataset_t_bound,
                        train_dataset_r_min_bound,
                        train_dataset_r_maxa_bound,
                        train_dataset_r_maxc_bound,
                        train_dataset_deg_i0_a_bound,
                        train_dataset_deg_ds_c_bound,
                        train_dataset_phie,
                        train_dataset_phis_c,
                        train_dataset_cs_a,
                        train_dataset_cs_c,
                    )
                ):
                    self.total_step = step + true_epoch_num * self.n_batch #전체 누적 스텝 카운터
                    self.step = step #현재 애폭 내 스텝

                    x_batch_trainList = tf.stack(
                        [
                            x_batch_train_phie,
                            x_batch_train_phis_c,
                        ],
                        axis=0,
                    )

                    x_cs_batch_trainList = tf.stack(
                        [
                            x_batch_train_cs_a,
                            x_batch_train_cs_c,
                        ],
                        axis=0,
                    )

                    x_params_batch_trainList = tf.stack(
                        [
                            x_params_batch_train_phie,
                            x_params_batch_train_phis_c,
                            x_params_batch_train_cs_a,
                            x_params_batch_train_cs_c,
                        ],
                        axis=0,
                    )
                    y_batch_trainList = tf.stack(
                        [
                            y_batch_train_phie,
                            y_batch_train_phis_c,
                            y_batch_train_cs_a,
                            y_batch_train_cs_c,
                        ],
                        axis=0,
                    )

                    int_col_pts = tf.stack(
                        [
                            t_int_col_pts,
                            r_a_int_col_pts,
                            r_c_int_col_pts,
                            r_maxa_int_col_pts,
                            r_maxc_int_col_pts,
                        ],
                        axis=0,
                    )
                    int_col_params = tf.stack(
                        [
                            deg_i0_a_int_col_params,
                            deg_ds_c_int_col_params,
                        ],
                        axis=0,
                    )

                    bound_col_pts = tf.stack(
                        [
                            t_bound_col_pts,
                            r_min_bound_col_pts,
                            r_maxa_bound_col_pts,
                            r_maxc_bound_col_pts,
                        ],
                        axis=0,
                    )

                    bound_col_params = tf.stack(
                        [
                            deg_i0_a_bound_col_params,
                            deg_ds_c_bound_col_params,
                        ],
                        axis=0,
                    )
                    
                    # 데이터 손실용 입력/파라미터/타깃을 target 축으로 묶어서 타깃 축을 기준으로 각 항목을 반복 처리하기 쉽도록 구조화함
                    time_s = time.time()
                    loss_info = self.train_step(
                        x_batch_trainList=x_batch_trainList,
                        x_cs_batch_trainList=x_cs_batch_trainList,
                        x_params_batch_trainList=x_params_batch_trainList,
                        y_batch_trainList=y_batch_trainList,
                        int_col_pts=int_col_pts,
                        int_col_params=int_col_params,
                        bound_col_pts=bound_col_pts,
                        bound_col_params=bound_col_params,
                        tmax=new_tmax,
                        gradient_threshold=gradient_threshold,
                    )
                    grads_model = loss_info[9]

                    self.applyGrad(grads_model) #Adam으로 한 스텝 업데이트
                    time_e = time.time()

                    mse = loss_info[0]
                    (
                        frac_intLoss,
                        frac_boundLoss,
                        frac_dataLoss,
                        frac_regLoss,
                        intTerms,
                        boundTerms,
                        dataTerms,
                        regTerms,
                    ) = loss_info[1:9]
                    
                    if not optimized: # 더버깅 시 차원 체크
                        self.check_loss_dim(
                            intTerms,
                            boundTerms,
                            dataTerms,
                            regTerms,
                        )

                    self.k_set_value(self.dsOptimizerModel.learning_rate, lr_m)
                    train_mse_loss = ( # 현재 스텝까지의 이동 평균 손실
                        (step) * train_mse_loss + tf.reduce_sum(mse)
                    ) / (step + 1)

                    time_per_step = ( # 현재 스텝까지의 평균 스텝 시간
                        (step) * (time_per_step) + (time_e - time_s)
                    ) / (step + 1)

                    if not optimized and step % self.freq == 0:
                        print_progress_bar( #진행바 출력
                            step,
                            self.n_batch,
                            prefix="Loss=%.2f i=%.2f b=%.2f d=%.2f r=%.2f, t/step=%.2g ms,  Epoch= %d / %d "
                            % (
                                train_mse_loss,
                                frac_intLoss,
                                frac_boundLoss,
                                frac_dataLoss,
                                frac_regLoss,
                                1e3 * time_per_step,
                                epoch + 1,
                                self.nEpochs,
                            ),
                            suffix="Complete",
                            length=20,
                            fill="#",
                        )
                    self.logLosses(
                        step + true_epoch_num * self.n_batch,
                        intTerms,
                        boundTerms,
                        dataTerms,
                    )
                    
                print_progress_bar(
                    epoch + 1,
                    self.nEpochs,
                    prefix="Loss=%.2f i=%.2f b=%.2f d=%.2f r=%.2f, t/step=%.2g ms,  Epoch= %d / %d "
                    % (
                        train_mse_loss,
                        frac_intLoss,
                        frac_boundLoss,
                        frac_dataLoss,
                        frac_regLoss,
                        1e3 * time_per_step,
                        epoch + 1,
                        self.nEpochs,
                    ),
                    suffix="Complete",
                    length=20,
                    fill="#",
                )
                bestLoss = self.logTraining( #가장 최선의 학습 결과를 저장함
                        true_epoch_num, mse=train_mse_loss, bestLoss=bestLoss
                )

                if currentEpoch_it == 1:
                    old_mse_loss = train_mse_loss
                    max_mse_loss = train_mse_loss
                    min_mse_loss = train_mse_loss

                elif currentEpoch_it > 1: # 현재 epoch 안에서 손실의 변화 추이를 추적함
                    if train_mse_loss > max_mse_loss:
                        max_mse_loss = train_mse_loss
                    if train_mse_loss < min_mse_loss:
                        min_mse_loss = train_mse_loss

                safe_save( #L-BGFS로 fine-tuning하기 전에 SGD 학습의 마지막 순간을 별도록 백업시킴
                    self.model,
                    os.path.join(self.modelFolder, "lastSGD.weights.h5"),
                    overwrite=True,
                )
                safe_save( #전체 훈련 과정에서 가장 최근 가중치
                    self.model,
                    os.path.join(self.modelFolder, "last.weights.h5"),
                    overwrite=True,
                )
                if (true_epoch_num * self.n_batch) % 1000 == 0:
                    safe_save( #모델이 1000스텝에 도달할때마다 별도의 체크포인트를 남김
                        self.model,
                        os.path.join(
                            self.modelFolder,
                            f"step_{true_epoch_num * self.n_batch}.weights.h5",
                        ),
                        overwrite=True,
                    )
                    print("\nSaved weights")

                true_epoch_num += 1
                if train_mse_loss > min_mse_loss: # 현재 손실이 이번 에폭 동안의 최솟값보다 크면 손실이 증가했다고 판단하여 loss_increase_occurence를 누적시킴
                    loss_increase_occurence += 1

                if self.useLossThreshold: #손실 임계값 사용 여부에 따른 분기
                    if self.gradualTime_sgd and epoch < self.nEpochs // 2:
                        if (
                            loss_increase_occurence >= 3 #손실 증가 누적이 3회 이상이면 조기 종료
                            or currentEpoch_it
                            >= min(inner_epochs, self.nEpochs // 2) #내부 반복 횟수가 상한에 도달해도 종료
                        ):
                            loss_increase_occurence = 0
                            currentEpoch_it = 0
                            break
                        else:
                            if train_mse_loss < lt: #손실이 LT 아래로 내려가면 조기 종료
                                loss_increase_occurence = 0
                                currentEpoch_it = 0
                                break
                    else:
                            if train_mse_loss < lt or currentEpoch_it >= min(
                                inner_epochs, self.nEpochs // 2
                            ): #손실이 LT 아래이거나 내부 반복 상한에 도달할 경우 종료
                                old_mse_loss = train_mse_loss
                                loss_increase_occurence = 0
                                currentEpoch_it = 0
                                break
                else:
                    loss_increase_occurence = 0
                    currentEpoch_it = 0
                    break

        if self.lbfgs: #LBGFS가 켜져 있으면 LBFGS 학습 시작
            print("\nStarting L-BFGS training")
            if self.gradualTime_sgd or self.gradualTime_lbfgs:
                tmax = self.params["tmax"] # gradualTime_sgd 또는 gradualTime_lbfgs가 켜져있다면 tmax를 넘겨서 내부에서 시간 상한을 명시함
            else:
                tmax = None

            changeSetUp = False
            if self.collocationMode.lower() == "random": #L-BFGS는 고정된 콜로케이션 포인트에서 더 안정적으로 동작하기 때문에, 모드가 random이면 임시로 fixed로 전환
                changeSetUp = True
                self.collocationMode = "fixed"
            self.run_SGD = False
            self.run_LBFGS = True

            nRemainingEp_lbfgs = self.nEpochs_lbfgs
            nDoneEp_lbfgs = 0
            if self.gradualTime_lbfgs:
                for istep_lbfgs in range(self.n_gradual_steps_lbfgs):
                    new_tmax = self.gradualTimeSchedule_lbfgs[istep_lbfgs] #사전에 만든 self.gradualTimeSchedule_lbfgs에서 꺼냄
                    print("")
                    print(f"GRAD {istep_lbfgs+1}/{self.n_gradual_steps_lbfgs}")
                    print("tmax = ", new_tmax)
                    print("")
                    bestLoss = self.runLBFGS( 
                        tmax=new_tmax, #이번 스케줄에서 사용할 시간 상한
                        nIter=self.nEpochs_start_lbfgs #이번 호출에서 L-BFGS 반복 횟수
                        + self.nEp_per_gradual_step,
                        epochDoneLBFGS=nDoneEp_lbfgs, #로그, 스냅샷, 진행률 표시에 쓰이는 누적 카운터
                        epochDoneSGD=true_epoch_num,
                        bestLoss=bestLoss, #가장 낮은 손실을 저장/전달하여 LBFS 내부에서 개선 여부/베스트 모델 저장에 활용
                        learningRateLBFGS=learningRateLBFGS, #LBGFS의 라인서치/스텝 크기 스케일 파라미터
                        gradient_threshold=gradient_threshold, # 필요 시 global-norm clippig 사용
                    )
                    nRemainingEp_lbfgs -= self.nEp_per_gradual_step #nRemainingEp_lbfgs 에서 이번 스텝 소모분 차감
                    nDoneEp_lbfgs += ( #누적 완료 수를 합산함
                        self.nEpochs_start_lbfgs + self.nEp_per_gradual_step
                    )

            print("")

            bestLoss = self.runLBFGS( #최종 L-BGFS를 한번 더 수행함, 만약 위의 스케줄에서 LBFGS를 사용하지 않았다면 여기서 처음으로 수행됨
                tmax=tmax,
                nIter=nRemainingEp_lbfgs,
                epochDoneLBFGS=nDoneEp_lbfgs,
                epochDoneSGD=true_epoch_num,
                bestLoss=bestLoss,
                learningRateLBFGS=learningRateLBFGS,
                gradient_threshold=gradient_threshold,
            )

            if changeSetUp: #LBFGS전에 안정화를 위해 임시로 collocationMode를 fixed가 된경우 random으로 복구함
                self.collocationMode = "random"

            safe_save(#최종 학습 상태의 가중치를 저장함
                self.model,
                os.path.join(self.modelFolder, "last.weights.h5"),
                overwrite=True,
            )

        if self.gradualTime_sgd or self.gradualTime_lbfgs:
            tmax = self.params["tmax"]#최종 평가용 tmax 설정
        else:
            tmax = None
            
        unweighted_loss = self.get_unweighted_loss(#비가중 손실 계산
            self.int_col_pts,
            self.int_col_params,
            self.bound_col_pts,
            self.bound_col_params,
            [],
            [],
            [tf.convert_to_tensor(x) for x in self.xDataList_full],#데이터 손실용 x,x_params, y전체
            [tf.convert_to_tensor(x) for x in self.x_params_dataList_full],
            [tf.convert_to_tensor(y) for y in self.yDataList_full],
            self.n_batch_lbfgs,#LBFGS용 배치 수
            tmax=tmax,#위에서 정한 최종 평가 시간 상한
        )

        return unweighted_loss

    def prepareLog(self): #모델 학습을 시작하기 전에 로그와 설정 파일들을 초기화 하는 역할을 함
        os.makedirs(self.modelFolder, exist_ok=True)
        os.makedirs(self.logLossFolder, exist_ok=True)#모델 가중치, 설정, 체크포인트, 손실 관련 CSV, 그래프용 데이터 등이 저장되는 폴더가 없을 경우 만듬
        try:
            os.remove(os.path.join(self.modelFolder, "config.json"))
        except:
            pass
        try:
            os.remove(os.path.join(self.logLossFolder, "log.csv"))
        except:
            pass
        try:
            os.remove(os.path.join(self.logLossFolder, "interiorTerms.csv"))
        except:
            pass
        try:
            os.remove(os.path.join(self.logLossFolder, "boundaryTerms.csv"))
        except:
            pass
        try:
            os.remove(os.path.join(self.logLossFolder, "dataTerms.csv"))
        except:
            pass

        # 모델 하이퍼파라미터, 구조, 경로 등 설정 정보를 담고 있는 딕셔너리 config를 JSON 파일로 저장하여 이후 학습 재현이나 재학습 시 설정 복원에 사용됨
        with open(
            os.path.join(self.modelFolder, "config.json"), "w+"
        ) as outfile:
            # JSON이 읽을 수 있는 형식으로 모든 숯형 데이터 타입을 정제, float32는 직렬화 할 수 없어서 수행함
            for key in self.config:
                ent_type = str(type(self.config[key]))
                if "numpy.float" in ent_type and "32" in ent_type:
                    self.config[key] = float(self.config[key])
                elif key == "params_min" or key == "params_max":
                    for ientry, entry in enumerate(self.config[key]):
                        ent_type = str(type(self.config[key][ientry]))
                        if "numpy.float" in ent_type and "32" in ent_type:
                            self.config[key][ientry] = float(entry)

            json.dump(self.config, outfile, indent=4, sort_keys=True)

        # 각 로그 파일의 첫줄(열 이름)을 만드는 부분
        f = open(os.path.join(self.logLossFolder, "log.csv"), "a+")
        f.write("epoch;step;mseloss\n")
        f.close()
        f = open(os.path.join(self.logLossFolder, "interiorTerms.csv"), "a+")
        f.write("step;lossArray\n")
        f.close()
        f = open(os.path.join(self.logLossFolder, "boundaryTerms.csv"), "a+")
        f.write("step;lossArray\n")
        f.close()
        f = open(os.path.join(self.logLossFolder, "dataTerms.csv"), "a+")
        f.write("step;lossArray\n")
        f.close()

    def initLearningRateControl(
        self, learningRateModel
    ):
        # 학습률 파일 생성 및 기록
        f = open(os.path.join(self.modelFolder, "learningRateModel"), "w+")
        f.write(str(learningRateModel))
        f.close()
        # 수정 시간 저장
        self.learningRateModelStamp = os.stat(
            os.path.join(self.modelFolder, "learningRateModel")
        ).st_mtime
        
    def initLossThresholdControl(self, lossThreshold):
        # 손실 임계값 파일 생성 및 기록
        f = open(os.path.join(self.modelFolder, "lossThreshold"), "w+")
        f.write(str(lossThreshold))
        f.close()
        # 수정 시간 저장
        self.lossThresholdStamp = os.stat(
            os.path.join(self.modelFolder, "lossThreshold")
        ).st_mtime

    def update_param_file(self, param, param_old, mode): #학습 중 내부적으로 학습률이나 손실 임계값이 변경되면, 새로운 값을 모델 폴더 안의 제어 파일에 즉시 반영하는 역할
        #어떤 파일을 갱신할지 결정
        if mode == "lr_m":
            filename = os.path.join(self.modelFolder, "learningRateModel")
        elif mode == "lr_w":
            filename = os.path.join(self.modelFolder, "learningRateWeights")
        elif mode == "lt":
            filename = os.path.join(self.modelFolder, "lossThreshold")
            
        if abs(param - param_old) > 1e-15:# 파라미터의 변화가 있을 경우에만 업데이트함
            # 파일에 새 값을 기록함
            f = open(filename, "w+")
            try:
                f.write(str(param.numpy()))
            except:
                f.write(str(param))
            f.close()
            # 수정 시간(st_mtime) 갱신
            stamp = os.stat(filename).st_mtime
            if mode == "lr_m":
                self.learningRateModelStamp = stamp
            elif mode == "lr_w":
                self.learningRateWeightsStamp = stamp
            elif mode == "lt":
                self.lossThresholdStamp = stamp

    def k_set_value(self, x, value): #변수(x)에 대해 새로운 값을 대입하는 코드
        value = np.asarray(value, dtype=tf.as_dtype(x.dtype).as_numpy_dtype) # float64이므로 수정
        x.assign(value)

    def logTraining(self, epoch, mse, bestLoss, mse_unweighted=None): #학습 진행 상황을 기록하고, 현재/최적 모델 가중치와 콜로케이션 포인트들을 파일로 저장하는 epoch 마무리 루틴
        # 손실 로그 기록
        f = open(os.path.join(self.logLossFolder, "log.csv"), "a+")
        f.write(
                str(int(epoch)) #현재 epoch 번호
                + ";"
                + str(int(epoch * self.n_batch)) #지금까지의 전체 학습 스탭 수
                + ";"
                + str(mse.numpy()) # 현재 epoch의 손실값(MSE)
                + "\n"
        )
        f.close()
        
        # 에폭 손실값 선택
        if mse_unweighted is None:
            epochLoss = mse
        else:
            epochLoss = mse_unweighted

        # 모델의 마지막 가중치 저장
        safe_save(
            self.model,
            os.path.join(self.modelFolder, "lastSGD.weights.h5"),
            overwrite=True,
        )

        # 콜로케이션 포인트/파라미터 스냅샷 저장 (고정 격자일 때만)
        if self.collocationMode.lower() == "fixed":
            #데이터 기반 t,r 포이트 저장
            np.save(
                os.path.join(self.modelFolder, "t_data_col.npy"),
                [
                    np.array(self.xDataList_full[i][:, self.ind_t])
                    for i in range(len(self.dataTerms_rescale))
                ],
                allow_pickle=True,
            )
            np.save(
                os.path.join(self.modelFolder, "r_data_col.npy"),
                [
                    np.array(self.xDataList_full[i][:, self.ind_r])
                    for i in self.csDataTerms_ind
                ],
                allow_pickle=True,
            )
            # 내부/경계/정규화 시간 포인트 저장
            if self.gradualTime_sgd:
                #시간 스케일/스트레칭 적용하여 저장
                np.save(
                    os.path.join(self.modelFolder, "t_int_col.npy"),
                    self.stretchT(
                        self.int_col_pts[self.ind_int_col_t],
                        self.tmin_int_bound,
                        self.firstTime,
                        self.tmin_int_bound,
                        self.params["tmax"],
                    ),
                )
                np.save(
                    os.path.join(self.modelFolder, "t_bound_col.npy"),
                    self.stretchT(
                        self.bound_col_pts[self.ind_bound_col_t],
                        self.tmin_int_bound,
                        self.firstTime,
                        self.tmin_int_bound,
                        self.params["tmax"],
                    ),
                )
            else:
                #원본 인덱스로 바로 저장
                np.save(
                    os.path.join(self.modelFolder, "t_int_col.npy"),
                    np.array(self.int_col_pts[self.ind_int_col_t]),
                )
                np.save(
                    os.path.join(self.modelFolder, "t_bound_col.npy"),
                    np.array(self.bound_col_pts[self.ind_bound_col_t]),
                )
                
            #활성화된 내부(Interior) 방정식의 r 포인트/열화 파라미터 저장
            if self.activeInt:
                np.save(
                    os.path.join(self.modelFolder, "r_a_int_col.npy"),
                    np.array(self.int_col_pts[self.ind_int_col_r_a]),
                )
                np.save(
                    os.path.join(self.modelFolder, "r_c_int_col.npy"),
                    np.array(self.int_col_pts[self.ind_int_col_r_c]),
                )
                np.save(
                    os.path.join(self.modelFolder, "r_maxa_int_col.npy"),
                    np.array(self.int_col_pts[self.ind_int_col_r_maxa]),
                )
                np.save(
                    os.path.join(self.modelFolder, "r_maxc_int_col.npy"),
                    np.array(self.int_col_pts[self.ind_int_col_r_maxc]),
                )
                np.save(
                    os.path.join(self.modelFolder, "deg_i0_a_int_col.npy"),
                    np.array(
                        self.int_col_params[self.ind_int_col_params_deg_i0_a]
                    ),
                )
                np.save(
                    os.path.join(self.modelFolder, "deg_ds_c_int_col.npy"),
                    np.array(
                        self.int_col_params[self.ind_int_col_params_deg_ds_c]
                    ),
                )

            #활성화된 경계(Boundary) 조건의 r 포인트/열화 파라미터 저장
            if self.activeBound:
                np.save(
                    os.path.join(self.modelFolder, "r_min_bound_col.npy"),
                    np.array(self.bound_col_pts[self.ind_bound_col_r_min]),
                )
                np.save(
                    os.path.join(self.modelFolder, "r_maxa_bound_col.npy"),
                    np.array(self.bound_col_pts[self.ind_bound_col_r_maxa]),
                )
                np.save(
                    os.path.join(self.modelFolder, "r_maxc_bound_col.npy"),
                    np.array(self.bound_col_pts[self.ind_bound_col_r_maxc]),
                )
                np.save(
                    os.path.join(self.modelFolder, "deg_i0_a_bound_col.npy"),
                    np.array(
                        self.bound_col_params[
                            self.ind_bound_col_params_deg_i0_a
                        ]
                    ),
                )
                np.save(
                    os.path.join(self.modelFolder, "deg_ds_c_bound_col.npy"),
                    np.array(
                        self.bound_col_params[
                            self.ind_bound_col_params_deg_ds_c
                        ]
                    ),
                )

        # 최소 성능을 가지는 손실값 저장
        if bestLoss is None or epochLoss < bestLoss:
            bestLoss = epochLoss
            safe_save(
                self.model,
                os.path.join(self.modelFolder, "best.weights.h5"),
                overwrite=True,
            )
        return bestLoss

    def logLosses( # 학습 도중 손실 항들을 주기적으로 집계하여 csv 로그로 남기는 부분
        self, step, interiorTerms, boundaryTerms, dataTerms
    ):
        if step % self.freq == 0:
            if self.activeInt: #내부 손실항이 활성화 되어 있을 경우 내부 식의 평균 잔차 크기로 내부 손실항을 구함
                interiorTermsArray = [
                    np.mean(tf.square(interiorTerm))
                    for interiorTerm in interiorTerms
                ]
            else:
                interiorTermsArray = [] #활성화 되어 있지 않으면 빈 리스트로 둠
            interiorTermsArrayPercent = [ #각 항이 전체 내부 손실합에서 차지하는 비율을 계산함
                round(term / (1e-16 + sum(interiorTermsArray)), 2)
                for term in interiorTermsArray
            ]
            #내부항 로그 파일을 열어서 저장함
            f = open(
                os.path.join(self.logLossFolder, "interiorTerms.csv"), "a+"
            )
            f.write(
                str(int(step)) + ";" + str(interiorTermsArrayPercent) + "\n"
            )
            f.write(str(int(step)) + ";" + str(interiorTermsArray) + "\n")
            f.close()
            #경계항에 대한 손실값도 동일하게 저장
            if self.activeBound:
                boundaryTermsArray = [
                    np.mean(tf.square(boundaryTerm))
                    for boundaryTerm in boundaryTerms
                ]
            else:
                boundaryTermsArray = []
            boundaryTermsArrayPercent = [
                round(term / (1e-16 + sum(boundaryTermsArray)), 2)
                for term in boundaryTermsArray
            ]
            f = open(
                os.path.join(self.logLossFolder, "boundaryTerms.csv"), "a+"
            )
            f.write(
                str(int(step)) + ";" + str(boundaryTermsArrayPercent) + "\n"
            )
            f.write(str(int(step)) + ";" + str(boundaryTermsArray) + "\n")
            f.close()
            #데이터항에 대한 손실값도 동일한 방식으로 저장
            if self.activeData:
                dataTermsArray = [
                    np.mean(tf.square(dataTerm)) for dataTerm in dataTerms
                ]
            else:
                dataTermsArray = []
            dataTermsArrayPercent = [
                round(term / (1e-16 + sum(dataTermsArray)), 2)
                for term in dataTermsArray
            ]
            f = open(os.path.join(self.logLossFolder, "dataTerms.csv"), "a+")
            f.write(str(int(step)) + ";" + str(dataTermsArrayPercent) + "\n")
            f.write(str(int(step)) + ";" + str(dataTermsArray) + "\n")
            f.close()
            
        return
