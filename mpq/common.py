import mpq_quantize as mpq
import configure_ibex_bnn as bnn
import os
import sys
import numpy as np
import random

def create_ibex_qnn(net,name,device='cuda',BATCH_SIZE=32,epochs=20,lr=0.0001):

    model = bnn.Quant_Model(quant_model=net,input_sign=True)
    model = model.to(device)

    # 데이터 로더 준비
    trainloader, testloader = mpq.get_cifar10_loaders(
        batch_size=BATCH_SIZE, 
        num_workers=8
    )

    # 모델 학습
    model = mpq.train(
        model, 
        trainloader, 
        testloader,
        device=device, 
        epochs=epochs,
        lr=lr
    )

    model.eval()

    details = bnn.get_bnn_details(net)
    
    input = bnn.extract_input(model,testloader)

    # 파라미터 추출
    print("\n=== Extract Parameters ===")
    (weights, output_scales,
     int_biases, f_int_biases, shift_biases,
     int8_act_scales, add_scales,
     mul_vals, shift_vals,
     int_learnable_biases, prelu_muls, prelu_shifts) = bnn.get_bnn_params(model, details)

    # 헤더 파일 저장
    print("\n=== Header File ===")
    original_path = '../inference_codes/' + name + '/original'
    os.makedirs(original_path,  exist_ok = True)

    bnn.generate_Makefile(original_path, name)

    bnn.save_bnn_params(
        path=original_path,
        int_weights=weights,
        int_biases=f_int_biases,
        mul_vals=mul_vals,
        shift_vals=shift_vals,
        shift_biases=shift_biases,
        int_learnable_biases=int_learnable_biases,
        prelu_muls=prelu_muls,
        prelu_shifts=prelu_shifts
    )

    bnn.save_2d_inputs(path=original_path,input=input)

    # 추론 C 코드 생성
    bnn.generate_bnn_c_code(
        path=original_path,
        name=name,
        input=input,
        details=details,
        weights=weights,
        biases= int_biases,
        mul_vals=mul_vals,
        shift_vals=shift_vals,
        int_learnable_biases=int_learnable_biases,
        prelu_muls=prelu_muls,
        prelu_shifts=prelu_shifts
    )

    print("\n=== Python inference 결과값 ===")

    import torch
    input_tensor = torch.from_numpy(input).float()

    # 배치 차원 확인 (필요시 추가)
    if len(input_tensor.shape) == 3:
        input_tensor = input_tensor.unsqueeze(0)  # [C,H,W] → [1,C,H,W]

    # GPU 사용 시
    input_tensor = input_tensor.to(device)
    model = model.to(device)

    output = model(input_tensor)
    print("output:", output)








