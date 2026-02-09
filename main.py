import os
import sys
import time

import numpy as np

sys.path.append("util")
import shutil

import argument

# NN Stuff
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
from util.init_pinn import (
    initialize_nn,
    initialize_params,
)
from myNN import *


def do_training_only(input_params, nn): # 실질적인 학습을 수행하는 부분
    LEARNING_RATE_LBFGS = input_params["LEARNING_RATE_LBFGS"]
    LEARNING_RATE_MODEL = input_params["LEARNING_RATE_MODEL"] # 확인 필요
    LEARNING_RATE_MODEL_FINAL = input_params["LEARNING_RATE_MODEL_FINAL"] # 확인 필요
    GRADIENT_THRESHOLD = input_params["GRADIENT_THRESHOLD"]
    INNER_EPOCHS = input_params["INNER_EPOCHS"] # 확인 필요
    EPOCHS = input_params["EPOCHS"]
    ID = input_params["ID"]

    factorSchedulerModel = np.log(
        LEARNING_RATE_MODEL_FINAL / (LEARNING_RATE_MODEL + 1e-16)
    ) / ((EPOCHS + 1e-16) / 2)

    def schedulerModel(epoch, lr):
        if epoch < EPOCHS // 2:
            return lr # 전체 epoch의 절반까지는 학습과정에서 동일한 learning rate로 진행됨
        else:
            return max(
                lr * tf.math.exp(factorSchedulerModel),
                LEARNING_RATE_MODEL_FINAL,
            )


    time_start = time.time()
    unweighted_loss = nn.train(
        learningRateModel=LEARNING_RATE_MODEL,
        lrSchedulerModel=schedulerModel,
        learningRateLBFGS=LEARNING_RATE_LBFGS,
        inner_epochs=INNER_EPOCHS,
        gradient_threshold=GRADIENT_THRESHOLD,
    ) # 특정 에포크 이후에 손실 가중치 학습을 시작하도록 설정하는 파라미터로, 초기에는 모델이 데이터에 적응하는 데 집중하도록 하는 전략
    time_end = time.time()

    return time_end - time_start, unweighted_loss


def do_training(input_params, nn): # 순수하게 학습안 수행하고 최종 손실과 학습 시간만 반환받음
    ID = input_params["ID"]
    elapsedTime, unweighted_loss = do_training_only(input_params, nn)
    shutil.copytree(nn.modelFolder, "ModelFin_" + str(ID))
    shutil.copytree(nn.logLossFolder, "LogFin_" + str(ID))
    return elapsedTime, unweighted_loss


def main():
    # Read command line arguments
    args = argument.initArg() # 커맨드 라인 인자를 피싱함
    input_params = initialize_params(args) # 파싱된 인자를 기반으로 학습에 필요한 하이퍼파라미터들을 input_params형태로 정리함
    nn = initialize_nn(args=args, input_params=input_params) # 하이퍼파라미터를 활용해 initialize_nn을 활용하여 초기화시킴
    elapsed, unweighted_loss = do_training(input_params=input_params, nn=nn) # 모델 학습을 수행하는 함수 호출함
    print(f"Total time {elapsed:.2f}s") # 소요시간 호출
    print(f"Unweighted loss {unweighted_loss}") # 최종 손실값 호출


if __name__ == "__main__":
    main()
