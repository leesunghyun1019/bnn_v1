import numpy as np
import torch.nn as nn
import torch
from torch.autograd import Variable
import torch.nn.functional as F
import shutil
import brevitas.nn as qnn
from typing import Dict, List, Any, Optional, Tuple

from brevitas.quant import Int8WeightPerTensorFloat, Int8ActPerTensorFloat, Uint8ActPerTensorFloat
from brevitas.quant.scaled_int import Int32Bias
from brevitas.core.restrict_val import RestrictValueType


def generate_Makefile(path, name):
    with open(path + '/Makefile', 'w') as f:
        f.write('# Copyright lowRISC contributors.\n')
        f.write('# Licensed under the Apache License, Version 2.0, see LICENSE for details.\n')
        f.write('# SPDX-License-Identifier: Apache-2.0\n')
        f.write('#\n# Generate a baremetal application\n\n')
        f.write('# Name of the program $(PROGRAM).c will be added as a source file\n\n')
        
        f.write('PROGRAM = ' + name + '\n')
        f.write('PROGRAM_DIR := $(shell dirname $(realpath $(lastword $(MAKEFILE_LIST))))\n')
        f.write('# Any extra source files to include in the build. Use the upper case .S\n')
        f.write('# extension for assembly files\nEXTRA_SRCS :=\n\n')
        f.write('include ${PROGRAM_DIR}/../../common/common.mk')
    
    # shutil.copy(path + '/Makefile', path + '/../optimized')

    return

def quantize_multiplier(real_multiplier):
    
    s = 0

    # M >= 1일 때: 줄여야 함 (s가 음수가 됨)
    while real_multiplier >= 1.0:
        real_multiplier /= 2.0
        s -= 1

    while real_multiplier < 0.5:
        real_multiplier *= 2.0
        s += 1

    q = int(round(real_multiplier * (1 << 7)))

    # Handle the special case when the real multiplier was so close to 1
    # that its fixed-point approximation was undistinguishable from 1.
    # We handle this by dividing it by two, and remembering to decrement
    # the right shift amount.

    if q == (1 << 7):
        q //= 2
        s -= 1

    quantized_multiplier = int(q)
    right_shift = s

    return quantized_multiplier, right_shift

def get_bnn_details(module,details=None):

    if details is None:
        details=[]

    # Residual Blcck (downsample이 있는 경우)
    if hasattr(module,'downsample'):
        block_start_idx = len(details)
        main_layers=[]

        for name, layer in module.named_children():
            if name == 'downsample':
                continue

            layer_name = type(layer).__name__

            # LearnableBias
            if layer_name == 'LearnableBias':
                details.append({
                "layer_type": "LearnableBias",
                "out_channels": layer.bias.shape[1],
                })
                main_layers.append(len(details) - 1)
            
            elif isinstance(layer, qnn.QuantConv2d):
                details.append({
                    "layer_type": "Conv2d",
                    "in_channels": layer.in_channels,
                    "out_channels": layer.out_channels,
                    "kernel_size": layer.kernel_size,
                    "stride": layer.stride,
                    "padding": layer.padding,
                    "groups": layer.groups,
                    "bit_width":int(layer.quant_weight_bit_width()),
                })  
                main_layers.append(len(details) - 1)
            
            elif layer_name == 'QuantPReLU':
                details.append({
                    "layer_type": "PReLU",
                    "num_parameters": layer.num_parameters,
                })
                main_layers.append(len(details) - 1)

            else:
                get_bnn_details(layer, details)

        
        has_downsample=False
        ds_count=0
        
        if module.downsample is not None:
            has_downsample = True
            ds = module.downsample

            # 단일 conv
            if isinstance(ds, qnn.QuantConv2d):
                details.append({
                "layer_type": "Downsample_Conv2d",
                "in_channels": ds.in_channels,
                "out_channels": ds.out_channels,
                "kernel_size": ds.kernel_size,
                "stride": ds.stride,
                "padding": ds.padding,
                "groups": ds.groups,
                })
                ds_count+=1
            # 단일 AvgPool
            elif isinstance(ds, qnn.TruncAvgPool2d):
                details.append({
                    "layer_type": "Downsample_AvgPool2d",
                    "kernel_size": ds.kernel_size,
                    "stride": ds.stride,
                    "padding": ds.padding,
                })
                ds_count+=1
            # Sequential
            else:
                for ds_layer in ds.children():
                    if isinstance(ds_layer, qnn.QuantConv2d):
                        details.append({
                        "layer_type": "Downsample_Conv2d",
                        "in_channels": ds_layer.in_channels,
                        "out_channels": ds_layer.out_channels,
                        "kernel_size": ds_layer.kernel_size,
                        "stride": ds_layer.stride,
                        "padding": ds_layer.padding,
                        "groups": ds_layer.groups,
                        })
                        ds_count+=1
                    elif isinstance(ds_layer, qnn.TruncAvgPool2d):
                        details.append({
                            "layer_type": "Downsample_AvgPool2d",
                            "kernel_size": ds_layer.kernel_size,
                            "stride": ds_layer.stride,
                            "padding": ds_layer.padding,
                        })
                        ds_count+=1

        
        details.append({
            "layer_type": "Shortcut",
            "length": len(main_layers),
            "has_downsample": has_downsample,
            "ds_count":ds_count,
            })
    
    else:
        for name, layer in module.named_children():

            layer_name = type(layer).__name__

            # LearnableBias
            if layer_name == 'LearnableBias':
                details.append({
                    "layer_type": "LearnableBias",
                    "out_channels": layer.bias.shape[1],
                })

            elif isinstance(layer, qnn.QuantConv2d):
                details.append({
                    "layer_type": "Conv2d",
                    "in_channels": layer.in_channels,
                    "out_channels": layer.out_channels,
                    "kernel_size": layer.kernel_size,
                    "stride": layer.stride,
                    "padding": layer.padding,
                    "groups": layer.groups,
                    "bit_width":int(layer.quant_weight_bit_width()),
                })
            
            elif isinstance(layer, qnn.QuantLinear):
                details.append({
                    "layer_type": "Linear",
                    "in_features": layer.in_features,
                    "out_features": layer.out_features,
                })
            
            elif layer_name == 'QuantPReLU':
                details.append({
                    "layer_type": "PReLU",
                    "num_parameters": layer.num_parameters,
                })

            elif isinstance(layer, (nn.AdaptiveAvgPool2d, qnn.TruncAdaptiveAvgPool2d)):
                details.append({
                    "layer_type": "AdaptiveAvgPool2d",
                    "output_size": layer.output_size,
                })

            else:
                get_bnn_details(layer, details)

    return details


def get_bnn_params(quant_net,details):

    weights = []
    output_scales = []  # BNN: weight_scale, Int8: quant_bias_scale
    biases = []

    int8_act_scales = []
    add_scales = []

    learnable_biases = []
    prelu_weights = []

    def extract_quant_params(module):
        for name, submodule in module.named_children(): 
            # ---- Conv / Linear ----
            if isinstance(submodule, (qnn.QuantConv2d, qnn.QuantLinear)):
                if hasattr(submodule, 'quant_weight'):
                    qw = submodule.quant_weight()

                    if qw.bit_width == 1: # BNN
                        w_int = qw.int().cpu().detach().numpy()
                        out_scale = qw.scale.cpu().detach().numpy()

                    else: # Int8
                        w_int = submodule.int_weight().cpu().detach().numpy()
                        out_scale = submodule.quant_bias_scale().cpu().detach().numpy()
                    
                    weights.append(w_int)
                    output_scales.append(out_scale)
                    biases.append(submodule.int_bias().cpu().detach().numpy())
            
            # ---- Int8 Activation scales (QuantPReLU) ----
            if submodule.__class__.__name__ == 'QuantPReLU':
                int8_act_scales.append(submodule.quant.quant_act_scale().cpu().detach().numpy())

            # ---- input/output Int8 scale (Quant_Model) ----
            if isinstance(submodule, qnn.QuantIdentity):
                if name in ['quant_inp', 'o_quant','int8_act']:
                    int8_act_scales.append(submodule.quant_act_scale().cpu().detach().numpy())
            
            # ---- Add scales ----
            if isinstance(submodule, qnn.QuantEltwiseAdd):
                add_scale = submodule.output_quant.scale().cpu().detach().numpy()
                if add_scale.ndim == 0:
                    add_scale = np.array([add_scale])
                add_scales.append(add_scale)
            
            # ---- LearnableBias (ReActNet) ----
            if submodule.__class__.__name__ == 'LearnableBias':
                learnable_biases.append(submodule.bias.cpu().detach().numpy())
            
            # ---- PReLU ----
            if isinstance(submodule, nn.PReLU):
                prelu_weights.append(submodule.weight.cpu().detach().numpy())
            
            extract_quant_params(submodule)
    
    extract_quant_params(quant_net)

    #print(f"Collected: {len(weights)} weights, {len(int8_act_scales)} int8_act_scales, {len(add_scales)} add_scales")
    #print(f"ReActNet: {len(learnable_biases)} learnable_biases, {len(prelu_weights)} prelu_weights")

    # ============ 2. M & LearnableBias/PReLU ============
    mul_vals, shift_vals = [],[]
    int_learnable_biases = []
    prelu_muls, prelu_shifts = [],[]

    conv_idx = 0
    int8_act_idx = 0
    add_idx = 0
    lb_idx = 0
    prelu_idx = 0
    
    is_reactnet = len(learnable_biases) > 0

    for detail_idx, layer in enumerate(details):
        layer_type = layer['layer_type']

        if layer_type in ['Conv2d', 'Linear']:
            bit_width = layer.get('bit_width', 8)

            next_is_shortcut = (detail_idx + 1 < len(details) and 
                               details[detail_idx + 1]['layer_type'] in ['Shortcut', 'Downsample_Conv2d', 'Downsample_AvgPool2d'])

            if next_is_shortcut:
                # Conv -> Add
                M=output_scales[conv_idx]/add_scales[add_idx]
                mul, shift = quantize_multiplier(float(np.squeeze(M)))
                mul_vals.append(mul)
                shift_vals.append(shift)
                #print(f"M[{len(mul_vals)-1}] Conv[{conv_idx}] (→Add): output_scales[{conv_idx}] / add_scales[{add_idx}]")
            
            elif layer_type == 'Linear':
                # Linear → o_quant
                M = output_scales[conv_idx] / int8_act_scales[-1]
                mul, shift = quantize_multiplier(float(np.squeeze(M)))
                mul_vals.append(mul)
                shift_vals.append(shift)
                #print(f"M[{len(mul_vals)-1}] Linear[{conv_idx}] (→Int8): output_scales[{conv_idx}] / int8_act_scales[-1]")
            
            elif bit_width == 8:
                # INT8 Conv → int8_act (Conv1 requantization)
                # int8_act_scales: [quant_inp(0), int8_act(1), o_quant(2)]
                
                # int8_act_idx += 1  # 먼저 증가
                # M = output_scales[conv_idx] / int8_act_scales[int8_act_idx]
                
                M = output_scales[conv_idx] / int8_act_scales[1]
                mul, shift = quantize_multiplier(float(np.squeeze(M)))
                mul_vals.append(mul)
                shift_vals.append(shift)

            # else:
            #     # Conv → BinaryAct: M 불필요
            #     print(f"Conv[{conv_idx}] (→Binary): No rescale needed")
            
            conv_idx += 1
        
        
        # ---- Downsample Conv2d ----
        elif layer_type == 'Downsample_Conv2d':
            # Downsample Conv → Add
            M = output_scales[conv_idx] / add_scales[add_idx]
            mul, shift = quantize_multiplier(float(np.squeeze(M)))
            mul_vals.append(mul)
            shift_vals.append(shift)
            #print(f"M[{len(mul_vals)-1}] Downsample_Conv[{conv_idx}]( ->add): output_scales[{conv_idx}] / add_scales[{add_idx}]")
            conv_idx += 1
        
        # ---- Shortcut ----
        elif layer_type == 'Shortcut':
            # Identity shortcut의 rescale
            if not layer['has_downsample']:
                if is_reactnet and int8_act_idx > 1:
                    # ReActNet: PReLU 출력 / add_scale
                    M = int8_act_scales[int8_act_idx - 1] / add_scales[add_idx]
                    #print(f"M[{len(mul_vals)}] Identity Shortcut: int8_act_scales[{int8_act_idx-1}] / add_scales[{add_idx}]")
                
                else:
                    # XNOR-Net 또는 ReActNet 첫 블록
                    if add_idx == 0:
                        M = output_scales[0] / add_scales[add_idx]
                        #print(f"M[{len(mul_vals)}] Identity Shortcut (first): output_scales[0] / add_scales[{add_idx}]")
                    else:
                        M = add_scales[add_idx - 1] / add_scales[add_idx]
                        #print(f"M[{len(mul_vals)}] Identity Shortcut: add_scales[{add_idx-1}] / add_scales[{add_idx}]")
                    
                mul, shift = quantize_multiplier(float(np.squeeze(M)))
                mul_vals.append(mul)
                shift_vals.append(shift)

            # Add 후 처리
            if is_reactnet:
                # Add → PReLU → Int8Act
                int8_act_idx += 1
                M_add = add_scales[add_idx] / int8_act_scales[int8_act_idx]
                mul, shift = quantize_multiplier(float(np.squeeze(M_add)))
                mul_vals.append(mul)
                shift_vals.append(shift)
                #print(f"M[{len(mul_vals)-1}] prelu 이후: add_scales[{add_idx}] / int8_act_scales[{int8_act_idx}]")
            
            # else:
            #     # XNOR-Net: Add → BinaryAct: M 불필요
            #     print(f"Add[{add_idx}] (→Binary): No rescale needed")
            
            add_idx += 1

        # ---- LearnableBias (ReActNet) ----
        elif layer_type == 'LearnableBias':
            lb_position = lb_idx % 3  # 0: move0, 1: move1, 2: move2

            if lb_position == 0:
                # move0: 이전 레이어 출력 scale
                if lb_idx == 0:
                    #prev_scale = output_scales[0]
                    prev_scale = int8_act_scales[1]

                else:
                    prev_scale = int8_act_scales[int8_act_idx]
            
            elif lb_position == 1:
                # move1: add_scale
                prev_scale = add_scales[add_idx-1]
            
            else:
                # move2: int8_act_scale
                prev_scale = int8_act_scales[int8_act_idx]
            

            bias_float = learnable_biases[lb_idx].flatten()
            int_bias = np.round(bias_float / float(np.squeeze(prev_scale))).astype(np.int32)
            int_learnable_biases.append(int_bias)
            #print(f"LearnableBias[{lb_idx}] (pos={lb_position}): scale = {float(np.squeeze(prev_scale)):.6f}")
            lb_idx += 1

        # ---- PReLU ----
        elif layer_type == 'PReLU':
            alpha = prelu_weights[prelu_idx].flatten()
            muls, shifts = [], []
            for a in alpha:
                mul, shift = quantize_multiplier(float(a))
                muls.append(mul)
                shifts.append(shift)
            prelu_muls.append(muls)
            prelu_shifts.append(shifts)
            prelu_idx += 1
            #print(f"PReLU[{prelu_idx-1}]: {len(alpha)} parameters")

    # ============ 3. Conv/Linear Bias 처리 ============
    int_biases = []
    f_int_biases = []
    shift_biases = []
    
    for int_b in biases:
        shift_bias = np.clip(np.log2(np.abs(int_b) + 1e-10).astype(np.int32) - 6, a_min=0, a_max=None)
        r_bias = np.right_shift(int_b, shift_bias)
        f_int_biases.append(r_bias)
        l_bias = np.left_shift(r_bias, shift_bias)
        int_biases.append(l_bias)
        shift_biases.append(shift_bias)
    
    #print(f"\nTotal M values: {len(mul_vals)}")
    
    return (weights, output_scales,
            int_biases, f_int_biases, shift_biases,
            int8_act_scales, add_scales,
            mul_vals, shift_vals,
            int_learnable_biases, prelu_muls, prelu_shifts)

class Quant_Model(nn.Module):
    def __init__(self,quant_model,input_sign=True):
        super(Quant_Model, self).__init__()

        if input_sign:
            self.quant_inp = qnn.QuantIdentity(
                bit_width=8, 
                return_quant_tensor=True,
                act_quant=Uint8ActPerTensorFloat, 
                scaling_min_val=2e-16, 
                restrict_scaling_type=RestrictValueType.LOG_FP
            )
        
        else:
            self.quant_inp = qnn.QuantIdentity(
                bit_width=8, 
                return_quant_tensor=True,
                act_quant=Int8ActPerTensorFloat, 
                scaling_min_val=2e-16, 
                restrict_scaling_type=RestrictValueType.LOG_FP
            )

        self.sequential = quant_model

        self.o_quant = qnn.QuantIdentity(bit_width=8, return_quant_tensor=True)

    def forward(self,x):
        x = self.quant_inp(x)
        x = self.sequential(x)
        x = self.o_quant(x)
        return F.log_softmax(x, dim=1)


# def extract_input(model,testloader):
#     for test_imgs, _ in testloader:
#         t = (torch.round(Variable(test_imgs).float()/model.quant_inp.quant_act_scale().cpu()))
#         t = t.detach().cpu().numpy().astype(np.int16)[0]
#     t = np.expand_dims(t, axis = 0)

#     return t

def extract_input(model, testloader):
    for test_imgs, _ in testloader:
        t = (torch.round(Variable(test_imgs).float()/model.quant_inp.quant_act_scale().cpu()))
        # INT8 clipping 추가!
        t = torch.clamp(t, -128, 127)
        t = t.detach().cpu().numpy().astype(np.int8)[0]  # int16 → int8
    t = np.expand_dims(t, axis=0)
    return t

def save_2d_inputs(path, input):
    with open(path + '/ibex_inputs.h', 'w') as f:
        f.write('#ifndef IBEX_INPUTS_H\n#define IBEX_INPUTS_H\n\n')
        test_batch_X_cnn_new = np.transpose(input, (2, 3, 1, 0))
        dims = np.shape(test_batch_X_cnn_new)
        st = 'static const int input[' + str(dims[0]) + '][' + str(dims[1]) + '][' + str(dims[2]) + ']['
        st += str(dims[3]) + '] = {\n'
        f.write(st)
        for n in range(dims[0]):
            f.write('\t{\n')

            for m in range(dims[1]):
                f.write('\t\t{\n')

                for k in range(dims[2]):
                    f.write('\t\t\t{')
                    for l in range(dims[3]-1):
                        f.write(str(test_batch_X_cnn_new[n][m][k][l]) + ', ')
                    if(dims[3] != 1):
                        f.write(str(test_batch_X_cnn_new[n][m][k][l+1]) + '}')
                    else:
                        f.write(str(test_batch_X_cnn_new[n][m][k][0]) + '}')

                    if(k != dims[2]-1):
                        f.write(',')
                f.write('\n')

                f.write('\t\t}')
                if(m != dims[1]-1):
                    f.write(',')

                f.write('\n')

            f.write('\t}')
            if(n != dims[0]-1):
                f.write(',')
            f.write('\n')

        f.write('};\n\n\n')
        f.write('#endif /* IBEX_INPUTS_H */')
    
    return 


def save_bnn_params(path, int_weights, int_biases, mul_vals, shift_vals, shift_biases,
                    int_learnable_biases=None, prelu_muls=None, prelu_shifts=None):
    wi = 0
    bi = 0
    fi = 0
    lbi = 0

    # ============ cnn_weights.h ============
    with open(path + '/cnn_weights.h', 'w') as f:
        f.write('#ifndef CNN_WEIGHTS_H\n#define CNN_WEIGHTS_H\n\n')
        
        # ---- Weights (F) ----
        for k in range(len(int_weights)):
            dims = np.shape(int_weights[k])
            mat = int_weights[k]   
            
            if(len(dims) == 2 or ((len(dims) == 4) and dims[2] == dims[3] == 1)):
                f.write('static const int ')
                if(len(dims) == 2):
                    wi += 1
                    f.write('W' + str(wi))                
                else:
                    mat = np.squeeze(mat, axis = (2,3))
                    fi += 1
                    f.write('F' + str(fi))
                    
                st = '[' + str(dims[0]) + ']' + '[' + str(dims[1]) + '] = {\n'
                f.write(st)
                for n in range(dims[0]):
                    f.write('\t{')
                    for m in range(dims[1] - 1):
                        f.write(str(mat[n][m]) + ', ')
                    if(dims[1] == 1):
                        f.write(str(mat[n][0]) + '}')
                    else:
                        f.write(str(mat[n][m+1]) + '}')
                    if(n != dims[0]-1):
                        f.write(',')
                    f.write('\n')
                f.write('};\n\n')
            
            elif (len(dims) == 3):
                dims = np.shape(mat)
                fi += 1
                st = 'static const int F' + str(fi) + '[' + str(dims[0]) + '][' + str(dims[1])
                st += '][' + str(dims[2]) + '] = {\n'
                f.write(st)

                for n in range(dims[0]):
                    f.write('\t{\n')
                    for l in range(dims[1]):
                        f.write('\t\t{')
                        for h in range(dims[2] - 1):
                            f.write(str(mat[n][l][h]) + ', ')
                        if dims[2] != 1:
                            f.write(str(mat[n][l][dims[2] - 1]) + '}')
                        else:
                            f.write(str(mat[n][l][0]) + '}')
                        if (l != dims[1] - 1):
                            f.write(',')
                        f.write('\n')
                    f.write('\t}')
                    if n != dims[0] - 1:
                        f.write(',')
                    f.write('\n')
                f.write('};\n\n')
            
            elif(len(dims) == 4):
                mat = np.transpose(mat, (0, 2, 3, 1))
                dims = np.shape(mat)
                fi += 1
                st = 'static const int F' + str(fi) + '[' + str(dims[0]) + '][' + str(dims[1])
                st += '][' + str(dims[2]) + '][' + str(dims[3]) + '] = {\n'
                f.write(st)

                for n in range(dims[0]):
                    f.write('\t{\n')
                    for m in range(dims[1]):
                        f.write('\t\t{\n')
                        for l in range(dims[2]):
                            f.write('\t\t\t{')
                            for h in range(dims[3] - 1):
                                f.write(str(mat[n][m][l][h]) + ', ')
                            if(dims[3] != 1):
                                f.write(str(mat[n][m][l][h+1]) + '}')
                            else:
                                f.write(str(mat[n][m][l][0]) + '}')
                            if (l != dims[2]-1):
                                f.write(',')
                            f.write('\n')
                        f.write('\t\t}')
                        if (m != dims[1] - 1):
                            f.write(',')
                        f.write('\n')
                    f.write('\t}')
                    if (n != dims[0] - 1):
                        f.write(',')
                    f.write('\n')
                f.write('};\n\n')
        
        # ---- Biases (B) ----
        for k in range(len(int_biases)):
            dims = np.shape(int_biases[k])
            mat = int_biases[k]
            bi += 1
            st = 'static const int B' + str(bi) + '[' + str(dims[0]) + '] = {\n\t'
            f.write(st)

            for n in range(dims[0]):
                f.write(str(mat[n]))
                if(n != dims[0] - 1):
                    f.write(', ')
            f.write('\n};\n\n')
        
        # ---- Learnable Biases (LB) ----
        if int_learnable_biases is not None and len(int_learnable_biases) > 0:
            f.write('// LearnableBias (ReActNet)\n')
            for k in range(len(int_learnable_biases)):
                dims = np.shape(int_learnable_biases[k])
                mat = int_learnable_biases[k]
                lbi += 1
                st = 'static const int LB' + str(lbi) + '[' + str(dims[0]) + '] = {\n\t'
                f.write(st)

                for n in range(dims[0]):
                    f.write(str(mat[n]))
                    if(n != dims[0] - 1):
                        f.write(', ')
                f.write('\n};\n\n')

        f.write('#endif /* CNN_WEIGHTS_H */\n')

    # ============ ibex_cnn_params.h ============
    bi = 0
    with open(path + '/ibex_cnn_params.h', 'w') as f:
        f.write('#ifndef IBEX_CNN_PARAMS_H\n#define IBEX_CNN_PARAMS_H\n\n')

        # ---- Multipliers (MV) ----
        for i, mul_v in enumerate(mul_vals):
            f.write('#define MV' + str(i+1) + ' ' + str(mul_v) + '\n')
        
        f.write('\n')
        
        # ---- Shifts (SV) ----
        for i, shift_v in enumerate(shift_vals):
            f.write('#define SV' + str(i+1) + ' ' + str(shift_v) + '\n')
        
        f.write('\n')
        
        # ---- Shift Biases (SB) ----
        for k in range(len(shift_biases)):
            dims = np.shape(shift_biases[k])
            mat = shift_biases[k]
            bi += 1
            st = 'static const int SB' + str(bi) + '[' + str(dims[0]) + '] = {\n\t'
            f.write(st)

            for n in range(dims[0]):
                f.write(str(mat[n]))
                if(n != dims[0] - 1):
                    f.write(', ')
            f.write('\n};\n\n')
        
        # ---- PReLU Multipliers & Shifts ----
        if prelu_muls is not None and len(prelu_muls) > 0:
            f.write('// PReLU parameters (ReActNet)\n')
            for i, muls in enumerate(prelu_muls):
                dims = len(muls)
                st = 'static const int PRELU_MUL' + str(i+1) + '[' + str(dims) + '] = {\n\t'
                f.write(st)
                for n in range(dims):
                    f.write(str(muls[n]))
                    if(n != dims - 1):
                        f.write(', ')
                f.write('\n};\n\n')
            
            for i, shifts in enumerate(prelu_shifts):
                dims = len(shifts)
                st = 'static const int PRELU_SHIFT' + str(i+1) + '[' + str(dims) + '] = {\n\t'
                f.write(st)
                for n in range(dims):
                    f.write(str(shifts[n]))
                    if(n != dims - 1):
                        f.write(', ')
                f.write('\n};\n\n')
            
        f.write('#endif /* IBEX_CNN_PARAMS_H */\n')

    return


def generate_bnn_c_code(
    path, 
    name, 
    input,              
    details,                  # get_bnn_details 결과
    weights,                  # int weights
    biases,                   # int biases
    mul_vals, shift_vals,      # M값들
    int_learnable_biases=None,     # LearnableBias용 (ReActNet)
    prelu_muls=None, prelu_shifts=None # PReLU alpha (ReActNet)
):
    """
    XNOR-Net / ReActNet 통합 C 코드 생성기
    """
    
    # ============ 0. 모델 타입 감지 ============
    is_reactnet = any(d['layer_type'] == 'LearnableBias' for d in details)
    
    # ============ 1. Pre-parse Block Structure ============
    block_info = {}
    conv_counter = 0
    
    for idx, detail in enumerate(details):
        layer_type = detail['layer_type']
        
        if layer_type in ['Conv2d', 'Downsample_Conv2d']:
            conv_counter += 1
        
        if layer_type == 'Shortcut':
            length = detail['length']
            has_ds = detail.get('has_downsample', False)
            ds_count = detail.get('ds_count', 0)
            
            if has_ds:
                main_start = idx - length - ds_count
            else:
                main_start = idx - length
            
            input_layer = main_start - 1
            
            if has_ds:
                ds_fi = conv_counter
                if input_layer < 0:
                    input_fi = 0
                else:
                    input_fi = sum(1 for i, d in enumerate(details[:input_layer+1])
                                   if d['layer_type'] in ['Conv2d', 'Downsample_Conv2d'])
            else:
                ds_fi = None
                input_fi = None
            
            block_info[idx] = {
                'main_start': main_start,
                'input_layer': input_layer,
                'ds_fi': ds_fi,
                'input_fi': input_fi,
                'has_downsample': has_ds,
                'ds_count': ds_count,
            }
    
    # ============ 2. 파일 생성 시작 ============
    with open(path + '/' + name + '.c', 'w') as f:
        
        # ============ 2.1 Header Includes ============
        f.write('#include "simple_system_common.h"\n')
        f.write('#include "cnn_weights.h"\n')
        f.write('#include "ibex_cnn_params.h"\n')
        f.write('#include "ibex_inputs.h"\n\n')
        
        f.write('#include "conv2d.h"\n')
        f.write('#include "fully_connected.h"\n')
        f.write('#include "dws_conv.h"\n')
        
        if is_reactnet:
            f.write('#include "reactnet.h"\n')
        
        f.write('\n')
        
        # ============ 2.2 Macro Definitions ============
        f.write('#define IMG_SZ ' + str(np.shape(input)[2]) + '\n')
        f.write('#define NUM_FIL0 ' + str(np.shape(input)[1]) + '\n\n')
        
        # FILTER 크기
        fi = 1
        for w in weights:
            if len(w.shape) == 4:
                f.write('#define FILTER' + str(fi) + ' ' + str(w.shape[2]) + '\n')
                fi += 1
        f.write('\n')
        
        # NUM_FIL
        fi = 1
        for w in weights:
            if len(w.shape) == 4:
                f.write('#define NUM_FIL' + str(fi) + ' ' + str(w.shape[0]) + '\n')
                fi += 1
        f.write('\n')
        
        # STRIDE
        fi = 1
        for detail in details:
            if detail['layer_type'] in ['Conv2d', 'Downsample_Conv2d']:
                f.write('#define STRIDE' + str(fi) + ' ' + str(detail['stride'][0]) + '\n')
                fi += 1
        f.write('\n')
        
        # PAD
        fi = 1
        for detail in details:
            if detail['layer_type'] in ['Conv2d', 'Downsample_Conv2d']:
                if detail['padding'] == 'same':
                    pad_val = (detail['kernel_size'][0] - 1) // 2
                    f.write('#define PAD_TB' + str(fi) + ' ' + str(pad_val) + '\n')
                    f.write('#define PAD_LR' + str(fi) + ' ' + str(pad_val) + '\n')
                elif detail['padding'] == 'valid':
                    f.write('#define PAD_TB' + str(fi) + ' 0\n')
                    f.write('#define PAD_LR' + str(fi) + ' 0\n')
                else:
                    f.write('#define PAD_TB' + str(fi) + ' ' + str(detail['padding'][0]) + '\n')
                    f.write('#define PAD_LR' + str(fi) + ' ' + str(detail['padding'][0]) + '\n')
                f.write('\n')
                fi += 1
        
        # Downsample AvgPool (ReActNet)
        pool_idx = 1
        for detail in details:
            if detail['layer_type'] == 'Downsample_AvgPool2d':
                f.write('#define DS_POOL_SIZE' + str(pool_idx) + ' ' + str(detail['kernel_size']) + '\n')
                f.write('#define DS_POOL_STRIDE' + str(pool_idx) + ' ' + str(detail['stride']) + '\n')
                f.write('\n')
                pool_idx += 1
        
        # OUT_DIM
        f.write('#define OUT_DIM ' + str(weights[-1].shape[0]) + '\n\n')
        
        f.write('#define SAMPLES 1\n')
        f.write('int outs[SAMPLES][OUT_DIM];\n\n')
        
        f.write('void ' + name + '() {\n\n')
        
        # ============ 3. Dimension Calculations ============
        layer_idx = 1
        fi = 1
        ds_pool_idx = 1
        
        for idx, detail in enumerate(details):
            layer_type = detail['layer_type']
            
            if layer_type == 'Conv2d':
                f.write('\tint dout' + str(layer_idx) + ' = NUM_FIL' + str(fi) + ';\n')
                
                if layer_idx == 1:
                    f.write('\tint hout1 = ((IMG_SZ - FILTER1 + 2 * PAD_TB1) / STRIDE1) + 1;\n')
                    f.write('\tint wout1 = ((IMG_SZ - FILTER1 + 2 * PAD_LR1) / STRIDE1) + 1;\n')
                else:
                    prev = layer_idx - 1
                    f.write('\tint hout' + str(layer_idx) + ' = ((hout' + str(prev) + ' - FILTER' + str(fi))
                    f.write(' + 2 * PAD_TB' + str(fi) + ') / STRIDE' + str(fi) + ') + 1;\n')
                    f.write('\tint wout' + str(layer_idx) + ' = ((wout' + str(prev) + ' - FILTER' + str(fi))
                    f.write(' + 2 * PAD_LR' + str(fi) + ') / STRIDE' + str(fi) + ') + 1;\n')
                
                f.write('\n')
                fi += 1
                layer_idx += 1
            
            elif layer_type == 'LearnableBias':
                prev = layer_idx - 1
                f.write('\tint dout' + str(layer_idx) + ' = dout' + str(prev) + ';\n')
                f.write('\tint hout' + str(layer_idx) + ' = hout' + str(prev) + ';\n')
                f.write('\tint wout' + str(layer_idx) + ' = wout' + str(prev) + ';\n')
                f.write('\n')
                layer_idx += 1
            
            elif layer_type == 'PReLU':
                prev = layer_idx - 1
                f.write('\tint dout' + str(layer_idx) + ' = dout' + str(prev) + ';\n')
                f.write('\tint hout' + str(layer_idx) + ' = hout' + str(prev) + ';\n')
                f.write('\tint wout' + str(layer_idx) + ' = wout' + str(prev) + ';\n')
                f.write('\n')
                layer_idx += 1
            
            elif layer_type == 'Downsample_AvgPool2d':
                input_layer_idx = None
                for shortcut_idx, info in block_info.items():
                    if shortcut_idx > idx and info['has_downsample']:
                        input_layer_idx = info['input_layer']
                        break
                
                if input_layer_idx is None or input_layer_idx < 0:
                    input_name = 'IMG_SZ'
                    input_d = 'NUM_FIL0'
                else:
                    c_input = input_layer_idx + 1
                    input_name = 'hout' + str(c_input)
                    input_d = 'dout' + str(c_input)
                
                f.write('\tint dout' + str(layer_idx) + '_ds = ' + input_d + ';\n')
                f.write('\tint hout' + str(layer_idx) + '_ds = ' + input_name + ' / DS_POOL_STRIDE' + str(ds_pool_idx) + ';\n')
                f.write('\tint wout' + str(layer_idx) + '_ds = wout' + str(c_input) + ' / DS_POOL_STRIDE' + str(ds_pool_idx) + ';\n')
                f.write('\n')
                ds_pool_idx += 1
                layer_idx += 1
            
            elif layer_type == 'Downsample_Conv2d':
                prev_is_avgpool = (idx > 0 and details[idx-1]['layer_type'] == 'Downsample_AvgPool2d')
                
                if prev_is_avgpool:
                    prev_ds = layer_idx - 1
                    f.write('\tint dout' + str(layer_idx) + '_ds = NUM_FIL' + str(fi) + ';\n')
                    f.write('\tint hout' + str(layer_idx) + '_ds = ((hout' + str(prev_ds) + '_ds - FILTER' + str(fi))
                    f.write(' + 2 * PAD_TB' + str(fi) + ') / STRIDE' + str(fi) + ') + 1;\n')
                    f.write('\tint wout' + str(layer_idx) + '_ds = ((wout' + str(prev_ds) + '_ds - FILTER' + str(fi))
                    f.write(' + 2 * PAD_LR' + str(fi) + ') / STRIDE' + str(fi) + ') + 1;\n')
                else:
                    input_layer_idx = None
                    for shortcut_idx, info in block_info.items():
                        if shortcut_idx > idx:
                            input_layer_idx = info['input_layer']
                            break
                    
                    if input_layer_idx is None or input_layer_idx < 0:
                        input_h = 'IMG_SZ'
                    else:
                        input_h = 'hout' + str(input_layer_idx + 1)
                    
                    f.write('\tint dout' + str(layer_idx) + '_ds = NUM_FIL' + str(fi) + ';\n')
                    f.write('\tint hout' + str(layer_idx) + '_ds = ((' + input_h + ' - FILTER' + str(fi))
                    f.write(' + 2 * PAD_TB' + str(fi) + ') / STRIDE' + str(fi) + ') + 1;\n')
                    f.write('\tint wout' + str(layer_idx) + '_ds = ((' + input_h + ' - FILTER' + str(fi))
                    f.write(' + 2 * PAD_LR' + str(fi) + ') / STRIDE' + str(fi) + ') + 1;\n')
                
                f.write('\n')
                fi += 1
                layer_idx += 1
            
            elif layer_type == 'Shortcut':
                if detail.get('has_downsample'):
                    ds_idx = layer_idx - 1
                    f.write('\tint dout' + str(layer_idx) + ' = dout' + str(ds_idx) + '_ds;\n')
                    f.write('\tint hout' + str(layer_idx) + ' = hout' + str(ds_idx) + '_ds;\n')
                    f.write('\tint wout' + str(layer_idx) + ' = wout' + str(ds_idx) + '_ds;\n')
                else:
                    prev = layer_idx - 1
                    f.write('\tint dout' + str(layer_idx) + ' = dout' + str(prev) + ';\n')
                    f.write('\tint hout' + str(layer_idx) + ' = hout' + str(prev) + ';\n')
                    f.write('\tint wout' + str(layer_idx) + ' = wout' + str(prev) + ';\n')
                f.write('\n')
                layer_idx += 1
            
            elif layer_type == 'AdaptiveAvgPool2d':
                prev = layer_idx - 1
                output_size = detail['output_size'][0]
                f.write('\tint dout' + str(layer_idx) + ' = dout' + str(prev) + ';\n')
                f.write('\tint hout' + str(layer_idx) + ' = ' + str(output_size) + ';\n')
                f.write('\tint wout' + str(layer_idx) + ' = ' + str(output_size) + ';\n')
                f.write('\n')
                layer_idx += 1
            
            elif layer_type == 'Linear':
                prev = layer_idx - 1
                f.write('\tint flatten_dim = dout' + str(prev) + ' * hout' + str(prev) + ' * wout' + str(prev) + ';\n')
                f.write('\n')
                break
        
        # ============ 4. Memory Allocations ============
        layer_idx = 1
        fi = 1
        
        f.write('\t// ========== Memory Allocations ==========\n')
        f.write('\tint in[IMG_SZ][IMG_SZ][NUM_FIL0];\n')
        f.write('\tint inp_dim[3] = {IMG_SZ, IMG_SZ, NUM_FIL0};\n\n')
        
        for idx, detail in enumerate(details):
            layer_type = detail['layer_type']
            
            if layer_type == 'Conv2d':
                f.write('\t// Layer ' + str(layer_idx) + ': Conv2d')
                if detail.get('bit_width') == 1:
                    f.write(' (Binary)\n')
                else:
                    f.write(' (INT8)\n')
                f.write('\tint out' + str(layer_idx) + '[hout' + str(layer_idx) + '][wout' + str(layer_idx) + '][dout' + str(layer_idx) + '];\n')
                f.write('\tint pad_' + str(fi) + '[4] = {PAD_TB' + str(fi) + ', PAD_TB' + str(fi))
                f.write(', PAD_LR' + str(fi) + ', PAD_LR' + str(fi) + '};\n')
                f.write('\tint outp_dim' + str(layer_idx) + '[3] = {hout' + str(layer_idx) + ', wout' + str(layer_idx) + ', dout' + str(layer_idx) + '};\n')
                
                if layer_idx == 1:
                    f.write('\tint f_dim' + str(fi) + '[4] = {NUM_FIL' + str(fi) + ', FILTER' + str(fi) + ', FILTER' + str(fi) + ', NUM_FIL0};\n')
                else:
                    prev_fi = fi - 1
                    f.write('\tint f_dim' + str(fi) + '[4] = {NUM_FIL' + str(fi) + ', FILTER' + str(fi) + ', FILTER' + str(fi) + ', NUM_FIL' + str(prev_fi) + '};\n')
                
                f.write('\n')
                fi += 1
                layer_idx += 1
            
            elif layer_type == 'LearnableBias':
                f.write('\t// Layer ' + str(layer_idx) + ': LearnableBias\n')
                f.write('\tint out' + str(layer_idx) + '[hout' + str(layer_idx) + '][wout' + str(layer_idx) + '][dout' + str(layer_idx) + '];\n')
                f.write('\tint outp_dim' + str(layer_idx) + '[3] = {hout' + str(layer_idx) + ', wout' + str(layer_idx) + ', dout' + str(layer_idx) + '};\n')
                f.write('\n')
                layer_idx += 1
            
            elif layer_type == 'PReLU':
                f.write('\t// Layer ' + str(layer_idx) + ': PReLU\n')
                f.write('\tint out' + str(layer_idx) + '[hout' + str(layer_idx) + '][wout' + str(layer_idx) + '][dout' + str(layer_idx) + '];\n')
                f.write('\tint outp_dim' + str(layer_idx) + '[3] = {hout' + str(layer_idx) + ', wout' + str(layer_idx) + ', dout' + str(layer_idx) + '};\n')
                f.write('\n')
                layer_idx += 1
            
            elif layer_type == 'Downsample_AvgPool2d':
                f.write('\t// Layer ' + str(layer_idx) + ': Downsample AvgPool\n')
                f.write('\tint out' + str(layer_idx) + '_ds[hout' + str(layer_idx) + '_ds][wout' + str(layer_idx) + '_ds][dout' + str(layer_idx) + '_ds];\n')
                f.write('\tint outp_dim' + str(layer_idx) + '_ds[3] = {hout' + str(layer_idx) + '_ds, wout' + str(layer_idx) + '_ds, dout' + str(layer_idx) + '_ds};\n')
                f.write('\n')
                layer_idx += 1
            
            elif layer_type == 'Downsample_Conv2d':
                f.write('\t// Layer ' + str(layer_idx) + ': Downsample Conv\n')
                f.write('\tint out' + str(layer_idx) + '_ds[hout' + str(layer_idx) + '_ds][wout' + str(layer_idx) + '_ds][dout' + str(layer_idx) + '_ds];\n')
                f.write('\tint pad_' + str(fi) + '[4] = {PAD_TB' + str(fi) + ', PAD_TB' + str(fi))
                f.write(', PAD_LR' + str(fi) + ', PAD_LR' + str(fi) + '};\n')
                f.write('\tint outp_dim' + str(layer_idx) + '_ds[3] = {hout' + str(layer_idx) + '_ds, wout' + str(layer_idx) + '_ds, dout' + str(layer_idx) + '_ds};\n')
                
                input_fi = None
                for shortcut_idx, info in block_info.items():
                    if shortcut_idx > idx:
                        input_fi = info['input_fi']
                        break
                
                is_1x1 = (detail['kernel_size'][0] == 1 and detail['kernel_size'][1] == 1)
                
                if is_1x1:
                    if input_fi is None or input_fi == 0:
                        f.write('\tint f_dim' + str(fi) + '[2] = {NUM_FIL' + str(fi) + ', NUM_FIL0};\n')
                    else:
                        f.write('\tint f_dim' + str(fi) + '[2] = {NUM_FIL' + str(fi) + ', NUM_FIL' + str(input_fi) + '};\n')
                else:
                    if input_fi is None or input_fi == 0:
                        f.write('\tint f_dim' + str(fi) + '[4] = {NUM_FIL' + str(fi) + ', FILTER' + str(fi) + ', FILTER' + str(fi) + ', NUM_FIL0};\n')
                    else:
                        f.write('\tint f_dim' + str(fi) + '[4] = {NUM_FIL' + str(fi) + ', FILTER' + str(fi) + ', FILTER' + str(fi) + ', NUM_FIL' + str(input_fi) + '};\n')
                
                f.write('\n')
                fi += 1
                layer_idx += 1
            
            elif layer_type == 'Shortcut':
                f.write('\t// Layer ' + str(layer_idx) + ': Shortcut (Add)\n')
                f.write('\tint out' + str(layer_idx) + '[hout' + str(layer_idx) + '][wout' + str(layer_idx) + '][dout' + str(layer_idx) + '];\n')
                f.write('\tint outp_dim' + str(layer_idx) + '[3] = {hout' + str(layer_idx) + ', wout' + str(layer_idx) + ', dout' + str(layer_idx) + '};\n')
                f.write('\n')
                layer_idx += 1
            
            elif layer_type == 'AdaptiveAvgPool2d':
                f.write('\t// Layer ' + str(layer_idx) + ': AdaptiveAvgPool\n')
                f.write('\tint out' + str(layer_idx) + '[hout' + str(layer_idx) + '][wout' + str(layer_idx) + '][dout' + str(layer_idx) + '];\n')
                f.write('\tint outp_dim' + str(layer_idx) + '[3] = {hout' + str(layer_idx) + ', wout' + str(layer_idx) + ', dout' + str(layer_idx) + '};\n')
                f.write('\n')
                layer_idx += 1
            
            elif layer_type == 'Linear':
                f.write('\t// Layer ' + str(layer_idx) + ': Flatten + Linear\n')
                f.write('\tint out_flatten[flatten_dim];\n')
                f.write('\tint out[OUT_DIM];\n')
                f.write('\n')
                break
        
        # ============ 5. Sample Loop + Input Copy ============
        f.write('\tfor (int iter = 0; iter < SAMPLES; iter++) {\n\n')
        
        f.write('\t\t// Copy input data\n')
        f.write('\t\tfor (int i = 0; i < IMG_SZ; i++) {\n')
        f.write('\t\t\tfor (int j = 0; j < IMG_SZ; j++) {\n')
        f.write('\t\t\t\tfor (int k = 0; k < NUM_FIL0; k++) {\n')
        f.write('\t\t\t\t\tin[i][j][k] = input[i][j][k][iter];\n')
        f.write('\t\t\t\t}\n')
        f.write('\t\t\t}\n')
        f.write('\t\t}\n\n')
        
        f.write('\t\tpcount_enable(1);\n\n')
        
        # ============ 6. Layer Execution ============
        f.write('\t\t// ========== Layer Execution ==========\n\n')
        
        layer_idx = 1
        fi = 1
        m_idx = 0
        lb_idx = 0
        prelu_idx = 0
        ds_pool_idx = 1
        
        for idx, detail in enumerate(details):
            layer_type = detail['layer_type']
            
            # ---- Conv2d (INT8) ----
            if layer_type == 'Conv2d' and detail.get('bit_width', 8) == 8:
                f.write('\t\t// Layer ' + str(layer_idx) + ': Conv2d (INT8)\n')
                if layer_idx == 1:
                    f.write('\t\tconv2(inp_dim, f_dim' + str(fi) + ', outp_dim' + str(layer_idx))
                    f.write(', in, F' + str(fi) + ', B' + str(fi) + ', out' + str(layer_idx))
                    f.write(', STRIDE' + str(fi) + ', pad_' + str(fi))
                    f.write(', MV' + str(m_idx + 1) + ', SV' + str(m_idx + 1) + ');\n\n')
                else:
                    prev = layer_idx - 1
                    f.write('\t\tconv2(outp_dim' + str(prev) + ', f_dim' + str(fi) + ', outp_dim' + str(layer_idx))
                    f.write(', out' + str(prev) + ', F' + str(fi) + ', B' + str(fi) + ', out' + str(layer_idx))
                    f.write(', STRIDE' + str(fi) + ', pad_' + str(fi))
                    f.write(', MV' + str(m_idx + 1) + ', SV' + str(m_idx + 1) + ');\n\n')
                
                m_idx += 1
                fi += 1
                layer_idx += 1
            
            # ---- Conv2d (Binary) ----
            elif layer_type == 'Conv2d' and detail.get('bit_width') == 1:
                f.write('\t\t// Layer ' + str(layer_idx) + ': BinConv2d\n')
                prev = layer_idx - 1
                f.write('\t\tbin_conv2(outp_dim' + str(prev) + ', f_dim' + str(fi) + ', outp_dim' + str(layer_idx))
                f.write(', out' + str(prev) + ', F' + str(fi) + ', B' + str(fi) + ', out' + str(layer_idx))
                f.write(', STRIDE' + str(fi) + ', pad_' + str(fi) + ');\n\n')
                
                fi += 1
                layer_idx += 1
            
            # ---- LearnableBias ----
            elif layer_type == 'LearnableBias':
                f.write('\t\t// Layer ' + str(layer_idx) + ': LearnableBias\n')
                prev = layer_idx - 1
                f.write('\t\tLearnableBias_Add(outp_dim' + str(prev) + ', out' + str(prev))
                f.write(', LB' + str(lb_idx + 1) + ', out' + str(layer_idx) + ');\n\n')
                
                lb_idx += 1
                layer_idx += 1
            
            # ---- PReLU ----
            elif layer_type == 'PReLU':
                f.write('\t\t// Layer ' + str(layer_idx) + ': PReLU\n')
                prev = layer_idx - 1
                f.write('\t\tPReLU(outp_dim' + str(prev) + ', out' + str(prev))
                f.write(', PRELU_MUL' + str(prelu_idx + 1) + ', PRELU_SHIFT' + str(prelu_idx + 1))
                f.write(', MV' + str(m_idx + 1) + ', SV' + str(m_idx + 1))
                f.write(', out' + str(layer_idx) + ');\n\n')
                
                prelu_idx += 1
                m_idx += 1
                layer_idx += 1
            
            # ---- Downsample_AvgPool2d ----
            elif layer_type == 'Downsample_AvgPool2d':
                input_layer_idx = None
                for shortcut_idx, info in block_info.items():
                    if shortcut_idx > idx and info['has_downsample']:
                        input_layer_idx = info['input_layer']
                        break
                
                f.write('\t\t// Layer ' + str(layer_idx) + ': Downsample AvgPool\n')
                
                if input_layer_idx is None or input_layer_idx < 0:
                    f.write('\t\tavgpool2(inp_dim, outp_dim' + str(layer_idx) + '_ds')
                    f.write(', in, out' + str(layer_idx) + '_ds')
                else:
                    c_input = input_layer_idx + 1
                    f.write('\t\tavgpool2(outp_dim' + str(c_input) + ', outp_dim' + str(layer_idx) + '_ds')
                    f.write(', out' + str(c_input) + ', out' + str(layer_idx) + '_ds')
                
                f.write(', DS_POOL_SIZE' + str(ds_pool_idx) + ', DS_POOL_STRIDE' + str(ds_pool_idx) + ');\n\n')
                
                ds_pool_idx += 1
                layer_idx += 1
            
            # ---- Downsample_Conv2d ----
            elif layer_type == 'Downsample_Conv2d':
                f.write('\t\t// Layer ' + str(layer_idx) + ': Downsample Conv (INT8)\n')
                
                prev_is_avgpool = (idx > 0 and details[idx-1]['layer_type'] == 'Downsample_AvgPool2d')
                is_1x1 = (detail['kernel_size'][0] == 1 and detail['kernel_size'][1] == 1)
                
                if prev_is_avgpool:
                    prev_ds = layer_idx - 1
                    if is_1x1:
                        f.write('\t\tpw_conv(outp_dim' + str(prev_ds) + '_ds, f_dim' + str(fi) + ', outp_dim' + str(layer_idx) + '_ds')
                        f.write(', out' + str(prev_ds) + '_ds, F' + str(fi) + ', B' + str(fi) + ', out' + str(layer_idx) + '_ds')
                        f.write(', STRIDE' + str(fi) + ');\n\n')
                    else:
                        f.write('\t\tconv2(outp_dim' + str(prev_ds) + '_ds, f_dim' + str(fi) + ', outp_dim' + str(layer_idx) + '_ds')
                        f.write(', out' + str(prev_ds) + '_ds, F' + str(fi) + ', B' + str(fi) + ', out' + str(layer_idx) + '_ds')
                        f.write(', STRIDE' + str(fi) + ', pad_' + str(fi) + ', 0, 0);\n\n')
                else:
                    input_layer_idx = None
                    for shortcut_idx, info in block_info.items():
                        if shortcut_idx > idx:
                            input_layer_idx = info['input_layer']
                            break
                    
                    if input_layer_idx is None or input_layer_idx < 0:
                        input_dim = 'inp_dim'
                        input_out = 'in'
                    else:
                        c_input = input_layer_idx + 1
                        input_dim = 'outp_dim' + str(c_input)
                        input_out = 'out' + str(c_input)
                    
                    if is_1x1:
                        f.write('\t\tpw_conv(' + input_dim + ', f_dim' + str(fi) + ', outp_dim' + str(layer_idx) + '_ds')
                        f.write(', ' + input_out + ', F' + str(fi) + ', B' + str(fi) + ', out' + str(layer_idx) + '_ds')
                        f.write(', STRIDE' + str(fi) + ');\n\n')
                    else:
                        f.write('\t\tconv2(' + input_dim + ', f_dim' + str(fi) + ', outp_dim' + str(layer_idx) + '_ds')
                        f.write(', ' + input_out + ', F' + str(fi) + ', B' + str(fi) + ', out' + str(layer_idx) + '_ds')
                        f.write(', STRIDE' + str(fi) + ', pad_' + str(fi) + ', 0, 0);\n\n')
                
                fi += 1
                layer_idx += 1
            
            # ---- Shortcut ----
            elif layer_type == 'Shortcut':
                info = block_info[idx]
                has_ds = info['has_downsample']
                length = detail['length']
                
                f.write('\t\t// Layer ' + str(layer_idx) + ': Shortcut (Add_Requant)\n')
                
                if has_ds:
                    ds_count = info['ds_count']
                    main_branch = layer_idx - 1 - ds_count
                    ds_branch = layer_idx - 1
                    
                    f.write('\t\tAdd_Requant(outp_dim' + str(layer_idx) + ', out' + str(main_branch))
                    f.write(', out' + str(ds_branch) + '_ds, out' + str(layer_idx))
                    f.write(', MV' + str(m_idx + 1) + ', SV' + str(m_idx + 1))
                    f.write(', MV' + str(m_idx + 2) + ', SV' + str(m_idx + 2) + ');\n\n')
                    
                    m_idx += 2
                
                else:
                    main_branch = layer_idx - 1
                    shortcut_branch = layer_idx - length - 1
                    
                    f.write('\t\tAdd_Requant(outp_dim' + str(layer_idx) + ', out' + str(main_branch))
                    f.write(', out' + str(shortcut_branch) + ', out' + str(layer_idx))
                    f.write(', MV' + str(m_idx + 1) + ', SV' + str(m_idx + 1))
                    f.write(', MV' + str(m_idx + 2) + ', SV' + str(m_idx + 2) + ');\n\n')
                    
                    m_idx += 2
                
                layer_idx += 1
            
            # ---- AdaptiveAvgPool2d ----
            elif layer_type == 'AdaptiveAvgPool2d':
                f.write('\t\t// Layer ' + str(layer_idx) + ': AdaptiveAvgPool\n')
                prev = layer_idx - 1
                output_size = detail['output_size'][0]
                f.write('\t\tAdaptiveAvgPool2D(outp_dim' + str(prev) + ', outp_dim' + str(layer_idx))
                f.write(', out' + str(prev) + ', out' + str(layer_idx) + ', ' + str(output_size) + ');\n\n')
                
                layer_idx += 1
            
            # ---- Linear ----
            elif layer_type == 'Linear':
                f.write('\t\t// Layer ' + str(layer_idx) + ': Flatten + Linear\n')
                prev = layer_idx - 1
                f.write('\t\tflatten(outp_dim' + str(prev) + ', out' + str(prev) + ', out_flatten);\n')
                f.write('\t\tmlp_layer(out_flatten, out, flatten_dim, OUT_DIM')
                f.write(', W1, B' + str(fi) + ', MV' + str(m_idx + 1) + ', SV' + str(m_idx + 1) + ');\n\n')
                
                m_idx += 1
                layer_idx += 1
        
        # ============ 7. Output ============
        f.write('\t\tpcount_enable(0);\n\n')
        f.write('\t\tputs("Output Layer Values:\\n");\n')
        f.write('\t\tfor (int i = 0; i < OUT_DIM; i++) {\n')
        f.write('\t\t\tputhex(out[i]);\n')
        f.write('\t\t\tputs("\\n");\n')
        f.write('\t\t}\n')
        f.write('\t}\n')
        f.write('}\n\n')
        
        # ============ 8. Main Function ============
        f.write('int main(void) {\n\n')
        f.write('\tpcount_enable(0);\n\n')
        f.write('\t' + name + '();\n\n')
        f.write('\treturn 0;\n')
        f.write('}\n')
    
    return

        
# def generate_bnn_c_code(
#     path, 
#     name, 
#     input,              
#     details,                  # get_bnn_details 결과
#     weights,                  # int weights
#     biases,                   # int biases
#     mul_vals, shift_vals,      # M값들
#     int_learnable_biases=None,     # LearnableBias용 (ReActNet)
#     prelu_muls=None, prelu_shifts=None # PReLU alpha (ReActNet)
# ):
#     """
#     XNOR-Net / ReActNet 통합 C 코드 생성기
#     """
    
#     # ============ 0. 모델 타입 감지 ============
#     is_reactnet = any(d['layer_type'] == 'LearnableBias' for d in details)
    
#     # ============ 1. Pre-parse Block Structure ============
#     block_info = {}
#     conv_counter = 0
    
#     for idx, detail in enumerate(details):
#         layer_type = detail['layer_type']
        
#         if layer_type in ['Conv2d', 'Downsample_Conv2d']:
#             conv_counter += 1
        
#         if layer_type == 'Shortcut':
#             length = detail['length']
#             has_ds = detail.get('has_downsample', False)
#             ds_count = detail.get('ds_count', 0)
            
#             if has_ds:
#                 main_start = idx - length - ds_count
#             else:
#                 main_start = idx - length
            
#             input_layer = main_start - 1
            
#             if has_ds:
#                 ds_fi = conv_counter
#                 if input_layer < 0:
#                     input_fi = 0
#                 else:
#                     input_fi = sum(1 for i, d in enumerate(details[:input_layer+1])
#                                    if d['layer_type'] in ['Conv2d', 'Downsample_Conv2d'])
#             else:
#                 ds_fi = None
#                 input_fi = None
            
#             block_info[idx] = {
#                 'main_start': main_start,
#                 'input_layer': input_layer,
#                 'ds_fi': ds_fi,
#                 'input_fi': input_fi,
#                 'has_downsample': has_ds,
#                 'ds_count': ds_count,
#             }
    
#     # ============ 2. 파일 생성 시작 ============
#     with open(path + '/' + name + '.c', 'w') as f:
        
#         # ============ 2.1 Header Includes ============
#         f.write('#include "simple_system_common.h"\n')
#         f.write('#include "cnn_weights.h"\n')
#         f.write('#include "ibex_cnn_params.h"\n')
#         f.write('#include "ibex_inputs.h"\n\n')
        
#         f.write('#include "conv2d.h"\n')
#         f.write('#include "fully_connected.h"\n')
#         f.write('#include "dws_conv.h"\n')
        
#         if is_reactnet:
#             f.write('#include "reactnet.h"\n')
        
#         f.write('\n')
        
#         # ============ 2.2 Macro Definitions ============
#         f.write('#define IMG_SZ ' + str(np.shape(input)[2]) + '\n')
#         f.write('#define NUM_FIL0 ' + str(np.shape(input)[1]) + '\n\n')
        
#         # FILTER 크기
#         fi = 1
#         for w in weights:
#             if len(w.shape) == 4:
#                 f.write('#define FILTER' + str(fi) + ' ' + str(w.shape[2]) + '\n')
#                 fi += 1
#         f.write('\n')
        
#         # NUM_FIL
#         fi = 1
#         for w in weights:
#             if len(w.shape) == 4:
#                 f.write('#define NUM_FIL' + str(fi) + ' ' + str(w.shape[0]) + '\n')
#                 fi += 1
#         f.write('\n')
        
#         # STRIDE
#         fi = 1
#         for detail in details:
#             if detail['layer_type'] in ['Conv2d', 'Downsample_Conv2d']:
#                 f.write('#define STRIDE' + str(fi) + ' ' + str(detail['stride'][0]) + '\n')
#                 fi += 1
#         f.write('\n')
        
#         # PAD
#         fi = 1
#         for detail in details:
#             if detail['layer_type'] in ['Conv2d', 'Downsample_Conv2d']:
#                 if detail['padding'] == 'same':
#                     pad_val = (detail['kernel_size'][0] - 1) // 2
#                     f.write('#define PAD_TB' + str(fi) + ' ' + str(pad_val) + '\n')
#                     f.write('#define PAD_LR' + str(fi) + ' ' + str(pad_val) + '\n')
#                 elif detail['padding'] == 'valid':
#                     f.write('#define PAD_TB' + str(fi) + ' 0\n')
#                     f.write('#define PAD_LR' + str(fi) + ' 0\n')
#                 else:
#                     f.write('#define PAD_TB' + str(fi) + ' ' + str(detail['padding'][0]) + '\n')
#                     f.write('#define PAD_LR' + str(fi) + ' ' + str(detail['padding'][0]) + '\n')
#                 f.write('\n')
#                 fi += 1
        
#         # Downsample AvgPool (ReActNet)
#         pool_idx = 1
#         for detail in details:
#             if detail['layer_type'] == 'Downsample_AvgPool2d':
#                 f.write('#define DS_POOL_SIZE' + str(pool_idx) + ' ' + str(detail['kernel_size']) + '\n')
#                 f.write('#define DS_POOL_STRIDE' + str(pool_idx) + ' ' + str(detail['stride']) + '\n')
#                 f.write('\n')
#                 pool_idx += 1
        
#         # OUT_DIM
#         f.write('#define OUT_DIM ' + str(weights[-1].shape[0]) + '\n\n')
        
#         f.write('#define SAMPLES 1\n')
#         f.write('int outs[SAMPLES][OUT_DIM];\n\n')
        
#         f.write('void ' + name + '() {\n\n')
        
#         # ============ 3. Dimension Calculations ============
#         layer_idx = 1
#         fi = 1
#         ds_pool_idx = 1
        
#         for idx, detail in enumerate(details):
#             layer_type = detail['layer_type']
            
#             if layer_type == 'Conv2d':
#                 f.write('\tint dout' + str(layer_idx) + ' = NUM_FIL' + str(fi) + ';\n')
                
#                 if layer_idx == 1:
#                     f.write('\tint hout1 = ((IMG_SZ - FILTER1 + 2 * PAD_TB1) / STRIDE1) + 1;\n')
#                     f.write('\tint wout1 = ((IMG_SZ - FILTER1 + 2 * PAD_LR1) / STRIDE1) + 1;\n')
#                 else:
#                     prev = layer_idx - 1
#                     f.write('\tint hout' + str(layer_idx) + ' = ((hout' + str(prev) + ' - FILTER' + str(fi))
#                     f.write(' + 2 * PAD_TB' + str(fi) + ') / STRIDE' + str(fi) + ') + 1;\n')
#                     f.write('\tint wout' + str(layer_idx) + ' = ((wout' + str(prev) + ' - FILTER' + str(fi))
#                     f.write(' + 2 * PAD_LR' + str(fi) + ') / STRIDE' + str(fi) + ') + 1;\n')
                
#                 f.write('\n')
#                 fi += 1
#                 layer_idx += 1
            
#             elif layer_type == 'LearnableBias':
#                 prev = layer_idx - 1
#                 f.write('\tint dout' + str(layer_idx) + ' = dout' + str(prev) + ';\n')
#                 f.write('\tint hout' + str(layer_idx) + ' = hout' + str(prev) + ';\n')
#                 f.write('\tint wout' + str(layer_idx) + ' = wout' + str(prev) + ';\n')
#                 f.write('\n')
#                 layer_idx += 1
            
#             elif layer_type == 'PReLU':
#                 prev = layer_idx - 1
#                 f.write('\tint dout' + str(layer_idx) + ' = dout' + str(prev) + ';\n')
#                 f.write('\tint hout' + str(layer_idx) + ' = hout' + str(prev) + ';\n')
#                 f.write('\tint wout' + str(layer_idx) + ' = wout' + str(prev) + ';\n')
#                 f.write('\n')
#                 layer_idx += 1
            
#             elif layer_type == 'Downsample_AvgPool2d':
#                 input_layer_idx = None
#                 for shortcut_idx, info in block_info.items():
#                     if shortcut_idx > idx and info['has_downsample']:
#                         input_layer_idx = info['input_layer']
#                         break
                
#                 if input_layer_idx is None or input_layer_idx < 0:
#                     input_name = 'IMG_SZ'
#                     input_d = 'NUM_FIL0'
#                 else:
#                     c_input = input_layer_idx + 1
#                     input_name = 'hout' + str(c_input)
#                     input_d = 'dout' + str(c_input)
                
#                 f.write('\tint dout' + str(layer_idx) + '_ds = ' + input_d + ';\n')
#                 f.write('\tint hout' + str(layer_idx) + '_ds = ' + input_name + ' / DS_POOL_STRIDE' + str(ds_pool_idx) + ';\n')
#                 f.write('\tint wout' + str(layer_idx) + '_ds = wout' + str(c_input) + ' / DS_POOL_STRIDE' + str(ds_pool_idx) + ';\n')
#                 #f.write('\tint wout' + str(layer_idx) + '_ds = ' + input_name + ' / DS_POOL_STRIDE' + str(ds_pool_idx) + ';\n')
#                 f.write('\n')
#                 ds_pool_idx += 1
#                 layer_idx += 1
            
#             # ---- Downsample_Conv2d Dimension 계산 ----
#             elif layer_type == 'Downsample_Conv2d':
#                 # 이전 레이어가 Downsample_AvgPool2d인지 확인
#                 prev_is_avgpool = (idx > 0 and details[idx-1]['layer_type'] == 'Downsample_AvgPool2d')
                
#                 if prev_is_avgpool:
#                     # ReActNet: AvgPool 출력 사용
#                     prev_ds = layer_idx - 1
#                     f.write('\tint dout' + str(layer_idx) + '_ds = NUM_FIL' + str(fi) + ';\n')
#                     f.write('\tint hout' + str(layer_idx) + '_ds = ((hout' + str(prev_ds) + '_ds - FILTER' + str(fi))
#                     f.write(' + 2 * PAD_TB' + str(fi) + ') / STRIDE' + str(fi) + ') + 1;\n')
#                     f.write('\tint wout' + str(layer_idx) + '_ds = ((wout' + str(prev_ds) + '_ds - FILTER' + str(fi))
#                     f.write(' + 2 * PAD_LR' + str(fi) + ') / STRIDE' + str(fi) + ') + 1;\n')
#                 else:
#                     # XNOR-Net: block 입력 사용
#                     input_layer_idx = None
#                     for shortcut_idx, info in block_info.items():
#                         if shortcut_idx > idx:
#                             input_layer_idx = info['input_layer']
#                             break
                    
#                     if input_layer_idx is None or input_layer_idx < 0:
#                         input_h = 'IMG_SZ'
#                     else:
#                         input_h = 'hout' + str(input_layer_idx + 1)
                    
#                     f.write('\tint dout' + str(layer_idx) + '_ds = NUM_FIL' + str(fi) + ';\n')
#                     f.write('\tint hout' + str(layer_idx) + '_ds = ((' + input_h + ' - FILTER' + str(fi))
#                     f.write(' + 2 * PAD_TB' + str(fi) + ') / STRIDE' + str(fi) + ') + 1;\n')
#                     f.write('\tint wout' + str(layer_idx) + '_ds = ((' + input_h + ' - FILTER' + str(fi))
#                     f.write(' + 2 * PAD_LR' + str(fi) + ') / STRIDE' + str(fi) + ') + 1;\n')
                
#                 f.write('\n')
#                 fi += 1
#                 layer_idx += 1
            
#             elif layer_type == 'Shortcut':
#                 if detail.get('has_downsample'):
#                     ds_idx = layer_idx - 1
#                     f.write('\tint dout' + str(layer_idx) + ' = dout' + str(ds_idx) + '_ds;\n')
#                     f.write('\tint hout' + str(layer_idx) + ' = hout' + str(ds_idx) + '_ds;\n')
#                     f.write('\tint wout' + str(layer_idx) + ' = wout' + str(ds_idx) + '_ds;\n')
#                 else:
#                     prev = layer_idx - 1
#                     f.write('\tint dout' + str(layer_idx) + ' = dout' + str(prev) + ';\n')
#                     f.write('\tint hout' + str(layer_idx) + ' = hout' + str(prev) + ';\n')
#                     f.write('\tint wout' + str(layer_idx) + ' = wout' + str(prev) + ';\n')
#                 f.write('\n')
#                 layer_idx += 1
            
#             elif layer_type == 'AdaptiveAvgPool2d':
#                 prev = layer_idx - 1
#                 output_size = detail['output_size'][0]
#                 f.write('\tint dout' + str(layer_idx) + ' = dout' + str(prev) + ';\n')
#                 f.write('\tint hout' + str(layer_idx) + ' = ' + str(output_size) + ';\n')
#                 f.write('\tint wout' + str(layer_idx) + ' = ' + str(output_size) + ';\n')
#                 f.write('\n')
#                 layer_idx += 1
            
#             elif layer_type == 'Linear':
#                 prev = layer_idx - 1
#                 f.write('\tint flatten_dim = dout' + str(prev) + ' * hout' + str(prev) + ' * wout' + str(prev) + ';\n')
#                 f.write('\n')
#                 break
        
#         # ============ 4. Memory Allocations ============
#         layer_idx = 1
#         fi = 1
        
#         f.write('\t// ========== Memory Allocations ==========\n')
#         f.write('\tint in[IMG_SZ][IMG_SZ][NUM_FIL0];\n')
#         f.write('\tint inp_dim[3] = {IMG_SZ, IMG_SZ, NUM_FIL0};\n\n')
        
#         for idx, detail in enumerate(details):
#             layer_type = detail['layer_type']
            
#             if layer_type == 'Conv2d':
#                 f.write('\t// Layer ' + str(layer_idx) + ': Conv2d')
#                 if detail.get('bit_width') == 1:
#                     f.write(' (Binary)\n')
#                 else:
#                     f.write(' (INT8)\n')
#                 f.write('\tint out' + str(layer_idx) + '[hout' + str(layer_idx) + '][wout' + str(layer_idx) + '][dout' + str(layer_idx) + '];\n')
#                 f.write('\tint pad_' + str(fi) + '[4] = {PAD_TB' + str(fi) + ', PAD_TB' + str(fi))
#                 f.write(', PAD_LR' + str(fi) + ', PAD_LR' + str(fi) + '};\n')
#                 f.write('\tint outp_dim' + str(layer_idx) + '[3] = {hout' + str(layer_idx) + ', wout' + str(layer_idx) + ', dout' + str(layer_idx) + '};\n')
                
#                 if layer_idx == 1:
#                     f.write('\tint f_dim' + str(fi) + '[4] = {NUM_FIL' + str(fi) + ', FILTER' + str(fi) + ', FILTER' + str(fi) + ', NUM_FIL0};\n')
#                 else:
#                     prev_fi = fi - 1
#                     f.write('\tint f_dim' + str(fi) + '[4] = {NUM_FIL' + str(fi) + ', FILTER' + str(fi) + ', FILTER' + str(fi) + ', NUM_FIL' + str(prev_fi) + '};\n')
                
#                 f.write('\n')
#                 fi += 1
#                 layer_idx += 1
            
#             elif layer_type == 'LearnableBias':
#                 f.write('\t// Layer ' + str(layer_idx) + ': LearnableBias\n')
#                 f.write('\tint out' + str(layer_idx) + '[hout' + str(layer_idx) + '][wout' + str(layer_idx) + '][dout' + str(layer_idx) + '];\n')
#                 f.write('\tint outp_dim' + str(layer_idx) + '[3] = {hout' + str(layer_idx) + ', wout' + str(layer_idx) + ', dout' + str(layer_idx) + '};\n')
#                 f.write('\n')
#                 layer_idx += 1
            
#             elif layer_type == 'PReLU':
#                 f.write('\t// Layer ' + str(layer_idx) + ': PReLU\n')
#                 f.write('\tint out' + str(layer_idx) + '[hout' + str(layer_idx) + '][wout' + str(layer_idx) + '][dout' + str(layer_idx) + '];\n')
#                 f.write('\tint outp_dim' + str(layer_idx) + '[3] = {hout' + str(layer_idx) + ', wout' + str(layer_idx) + ', dout' + str(layer_idx) + '};\n')
#                 f.write('\n')
#                 layer_idx += 1
            
#             elif layer_type == 'Downsample_AvgPool2d':
#                 f.write('\t// Layer ' + str(layer_idx) + ': Downsample AvgPool\n')
#                 f.write('\tint out' + str(layer_idx) + '_ds[hout' + str(layer_idx) + '_ds][wout' + str(layer_idx) + '_ds][dout' + str(layer_idx) + '_ds];\n')
#                 f.write('\tint outp_dim' + str(layer_idx) + '_ds[3] = {hout' + str(layer_idx) + '_ds, wout' + str(layer_idx) + '_ds, dout' + str(layer_idx) + '_ds};\n')
#                 f.write('\n')
#                 layer_idx += 1
            
#             elif layer_type == 'Downsample_Conv2d':
#                 f.write('\t// Layer ' + str(layer_idx) + ': Downsample Conv\n')
#                 f.write('\tint out' + str(layer_idx) + '_ds[hout' + str(layer_idx) + '_ds][wout' + str(layer_idx) + '_ds][dout' + str(layer_idx) + '_ds];\n')
#                 f.write('\tint pad_' + str(fi) + '[4] = {PAD_TB' + str(fi) + ', PAD_TB' + str(fi))
#                 f.write(', PAD_LR' + str(fi) + ', PAD_LR' + str(fi) + '};\n')
#                 f.write('\tint outp_dim' + str(layer_idx) + '_ds[3] = {hout' + str(layer_idx) + '_ds, wout' + str(layer_idx) + '_ds, dout' + str(layer_idx) + '_ds};\n')
                
#                 input_fi = None
#                 for shortcut_idx, info in block_info.items():
#                     if shortcut_idx > idx:
#                         input_fi = info['input_fi']
#                         break
                
#                 if input_fi is None or input_fi == 0:
#                     f.write('\tint f_dim' + str(fi) + '[4] = {NUM_FIL' + str(fi) + ', FILTER' + str(fi) + ', FILTER' + str(fi) + ', NUM_FIL0};\n')
#                 else:
#                     f.write('\tint f_dim' + str(fi) + '[4] = {NUM_FIL' + str(fi) + ', FILTER' + str(fi) + ', FILTER' + str(fi) + ', NUM_FIL' + str(input_fi) + '};\n')
                
#                 f.write('\n')
#                 fi += 1
#                 layer_idx += 1
            
#             elif layer_type == 'Shortcut':
#                 f.write('\t// Layer ' + str(layer_idx) + ': Shortcut (Add)\n')
#                 f.write('\tint out' + str(layer_idx) + '[hout' + str(layer_idx) + '][wout' + str(layer_idx) + '][dout' + str(layer_idx) + '];\n')
#                 f.write('\tint outp_dim' + str(layer_idx) + '[3] = {hout' + str(layer_idx) + ', wout' + str(layer_idx) + ', dout' + str(layer_idx) + '};\n')
#                 f.write('\n')
#                 layer_idx += 1
            
#             elif layer_type == 'AdaptiveAvgPool2d':
#                 f.write('\t// Layer ' + str(layer_idx) + ': AdaptiveAvgPool\n')
#                 f.write('\tint out' + str(layer_idx) + '[hout' + str(layer_idx) + '][wout' + str(layer_idx) + '][dout' + str(layer_idx) + '];\n')
#                 f.write('\tint outp_dim' + str(layer_idx) + '[3] = {hout' + str(layer_idx) + ', wout' + str(layer_idx) + ', dout' + str(layer_idx) + '};\n')
#                 f.write('\n')
#                 layer_idx += 1
            
#             elif layer_type == 'Linear':
#                 f.write('\t// Layer ' + str(layer_idx) + ': Flatten + Linear\n')
#                 f.write('\tint out_flatten[flatten_dim];\n')
#                 f.write('\tint out[OUT_DIM];\n')
#                 f.write('\n')
#                 break
        
#         # ============ 5. Sample Loop + Input Copy ============
#         f.write('\tfor (int iter = 0; iter < SAMPLES; iter++) {\n\n')
        
#         f.write('\t\t// Copy input data\n')
#         f.write('\t\tfor (int i = 0; i < IMG_SZ; i++) {\n')
#         f.write('\t\t\tfor (int j = 0; j < IMG_SZ; j++) {\n')
#         f.write('\t\t\t\tfor (int k = 0; k < NUM_FIL0; k++) {\n')
#         f.write('\t\t\t\t\tin[i][j][k] = input[i][j][k][iter];\n')
#         f.write('\t\t\t\t}\n')
#         f.write('\t\t\t}\n')
#         f.write('\t\t}\n\n')
        
#         f.write('\t\tpcount_enable(1);\n\n')
        
#         # ============ 6. Layer Execution ============
#         f.write('\t\t// ========== Layer Execution ==========\n\n')
        
#         layer_idx = 1
#         fi = 1           # filter index (weights, biases)
#         m_idx = 0        # M값 index
#         lb_idx = 0       # LearnableBias index
#         prelu_idx = 0    # PReLU index
#         ds_pool_idx = 1  # Downsample AvgPool index
        
#         for idx, detail in enumerate(details):
#             layer_type = detail['layer_type']
            
#             # ---- Conv2d (INT8) ----
#             if layer_type == 'Conv2d' and detail.get('bit_width', 8) == 8:
#                 f.write('\t\t// Layer ' + str(layer_idx) + ': Conv2d (INT8)\n')
#                 if layer_idx == 1:
#                     f.write('\t\tconv2(inp_dim, f_dim' + str(fi) + ', outp_dim' + str(layer_idx))
#                     f.write(', in, F' + str(fi) + ', B' + str(fi) + ', out' + str(layer_idx))
#                     f.write(', STRIDE' + str(fi) + ', pad_' + str(fi) + ');\n\n')
#                 else:
#                     prev = layer_idx - 1
#                     f.write('\t\tconv2(outp_dim' + str(prev) + ', f_dim' + str(fi) + ', outp_dim' + str(layer_idx))
#                     f.write(', out' + str(prev) + ', F' + str(fi) + ', B' + str(fi) + ', out' + str(layer_idx))
#                     f.write(', STRIDE' + str(fi) + ', pad_' + str(fi) + ');\n\n')
                
#                 fi += 1
#                 layer_idx += 1
            
#             # ---- Conv2d (Binary) ----
#             elif layer_type == 'Conv2d' and detail.get('bit_width') == 1:
#                 f.write('\t\t// Layer ' + str(layer_idx) + ': BinConv2d\n')
#                 prev = layer_idx - 1
#                 f.write('\t\tbin_conv2(outp_dim' + str(prev) + ', f_dim' + str(fi) + ', outp_dim' + str(layer_idx))
#                 f.write(', out' + str(prev) + ', F' + str(fi) + ', B' + str(fi) + ', out' + str(layer_idx))
#                 f.write(', STRIDE' + str(fi) + ', pad_' + str(fi) + ');\n\n')
                
#                 fi += 1
#                 layer_idx += 1
            
#             # ---- LearnableBias ----
#             elif layer_type == 'LearnableBias':
#                 f.write('\t\t// Layer ' + str(layer_idx) + ': LearnableBias\n')
#                 prev = layer_idx - 1
#                 f.write('\t\tLearnableBias_Add(outp_dim' + str(prev) + ', out' + str(prev))
#                 f.write(', LB' + str(lb_idx + 1) + ', out' + str(layer_idx) + ');\n\n')
                
#                 lb_idx += 1
#                 layer_idx += 1
            
#             # ---- PReLU ----
#             elif layer_type == 'PReLU':
#                 f.write('\t\t// Layer ' + str(layer_idx) + ': PReLU\n')
#                 prev = layer_idx - 1
#                 f.write('\t\tPReLU(outp_dim' + str(prev) + ', out' + str(prev))
#                 f.write(', PRELU_MUL' + str(prelu_idx + 1) + ', PRELU_SHIFT' + str(prelu_idx + 1))
#                 f.write(', MV' + str(m_idx + 1) + ', SV' + str(m_idx + 1))
#                 f.write(', out' + str(layer_idx) + ');\n\n')
                
#                 prelu_idx += 1
#                 m_idx += 1
#                 layer_idx += 1
            
#             # ---- Downsample_AvgPool2d ----
#             elif layer_type == 'Downsample_AvgPool2d':
#                 # block_info에서 input_layer 찾기
#                 input_layer_idx = None
#                 for shortcut_idx, info in block_info.items():
#                     if shortcut_idx > idx and info['has_downsample']:
#                         input_layer_idx = info['input_layer']
#                         break
                
#                 f.write('\t\t// Layer ' + str(layer_idx) + ': Downsample AvgPool\n')
                
#                 if input_layer_idx is None or input_layer_idx < 0:
#                     f.write('\t\tavgpool2(inp_dim, outp_dim' + str(layer_idx) + '_ds')
#                     f.write(', in, out' + str(layer_idx) + '_ds')
#                 else:
#                     c_input = input_layer_idx + 1
#                     f.write('\t\tavgpool2(outp_dim' + str(c_input) + ', outp_dim' + str(layer_idx) + '_ds')
#                     f.write(', out' + str(c_input) + ', out' + str(layer_idx) + '_ds')
                
#                 f.write(', DS_POOL_SIZE' + str(ds_pool_idx) + ', DS_POOL_STRIDE' + str(ds_pool_idx) + ');\n\n')
                
#                 ds_pool_idx += 1
#                 layer_idx += 1
            
#             # ---- Downsample_Conv2d ----
#             elif layer_type == 'Downsample_Conv2d':
#                 f.write('\t\t// Layer ' + str(layer_idx) + ': Downsample Conv (INT8)\n')
                
#                 # 이전 레이어가 Downsample_AvgPool2d인지 확인
#                 prev_is_avgpool = (idx > 0 and details[idx-1]['layer_type'] == 'Downsample_AvgPool2d')
                
#                 if prev_is_avgpool:
#                     # ReActNet: AvgPool 출력 사용
#                     prev_ds = layer_idx - 1
#                     f.write('\t\tconv2(outp_dim' + str(prev_ds) + '_ds, f_dim' + str(fi) + ', outp_dim' + str(layer_idx) + '_ds')
#                     f.write(', out' + str(prev_ds) + '_ds, F' + str(fi) + ', B' + str(fi) + ', out' + str(layer_idx) + '_ds')
#                     f.write(', STRIDE' + str(fi) + ', pad_' + str(fi) + ');\n\n')
#                 else:
#                     # XNOR-Net: block 입력 사용
#                     input_layer_idx = None
#                     for shortcut_idx, info in block_info.items():
#                         if shortcut_idx > idx:
#                             input_layer_idx = info['input_layer']
#                             break
                    
#                     if input_layer_idx is None or input_layer_idx < 0:
#                         input_dim = 'inp_dim'
#                         input_out = 'in'
#                     else:
#                         c_input = input_layer_idx + 1
#                         input_dim = 'outp_dim' + str(c_input)
#                         input_out = 'out' + str(c_input)
                    
#                     f.write('\t\tconv2(' + input_dim + ', f_dim' + str(fi) + ', outp_dim' + str(layer_idx) + '_ds')
#                     f.write(', ' + input_out + ', F' + str(fi) + ', B' + str(fi) + ', out' + str(layer_idx) + '_ds')
#                     f.write(', STRIDE' + str(fi) + ', pad_' + str(fi) + ');\n\n')
                
#                 fi += 1
#                 layer_idx += 1
            
#             # ---- Shortcut ----
#             elif layer_type == 'Shortcut':
#                 info = block_info[idx]
#                 has_ds = info['has_downsample']
#                 length = detail['length']
                
#                 f.write('\t\t// Layer ' + str(layer_idx) + ': Shortcut (Add_Requant)\n')
                
#                 if has_ds:
#                     # Downsample shortcut
#                     ds_count = info['ds_count']
#                     main_branch = layer_idx - 1 - ds_count  # main branch 마지막 출력
#                     ds_branch = layer_idx - 1              # downsample branch 출력
                    
#                     f.write('\t\tAdd_Requant(outp_dim' + str(layer_idx) + ', out' + str(main_branch))
#                     f.write(', out' + str(ds_branch) + '_ds, out' + str(layer_idx))
#                     f.write(', MV' + str(m_idx + 1) + ', SV' + str(m_idx + 1))
#                     f.write(', MV' + str(m_idx + 2) + ', SV' + str(m_idx + 2) + ');\n\n')
                    
#                     m_idx += 2
                
#                 else:
#                     # Identity shortcut
#                     main_branch = layer_idx - 1
#                     shortcut_branch = layer_idx - length - 1  # main 시작 전
                    
#                     f.write('\t\tAdd_Requant(outp_dim' + str(layer_idx) + ', out' + str(main_branch))
#                     f.write(', out' + str(shortcut_branch) + ', out' + str(layer_idx))
#                     f.write(', MV' + str(m_idx + 1) + ', SV' + str(m_idx + 1))
#                     f.write(', MV' + str(m_idx + 2) + ', SV' + str(m_idx + 2) + ');\n\n')
                    
#                     m_idx += 2
                
#                 layer_idx += 1
            
#             # ---- AdaptiveAvgPool2d ----
#             elif layer_type == 'AdaptiveAvgPool2d':
#                 f.write('\t\t// Layer ' + str(layer_idx) + ': AdaptiveAvgPool\n')
#                 prev = layer_idx - 1
#                 output_size = detail['output_size'][0]
#                 f.write('\t\tAdaptiveAvgPool2D(outp_dim' + str(prev) + ', outp_dim' + str(layer_idx))
#                 f.write(', out' + str(prev) + ', out' + str(layer_idx) + ', ' + str(output_size) + ');\n\n')
                
#                 layer_idx += 1
            
#             # ---- Linear ----
#             elif layer_type == 'Linear':
#                 f.write('\t\t// Layer ' + str(layer_idx) + ': Flatten + Linear\n')
#                 prev = layer_idx - 1
#                 f.write('\t\tflatten(outp_dim' + str(prev) + ', out' + str(prev) + ', out_flatten);\n')
#                 f.write('\t\tmlp_layer(out_flatten, out, flatten_dim, OUT_DIM')
#                 f.write(', W1, B' + str(fi) + ', MV' + str(m_idx + 1) + ', SV' + str(m_idx + 1) + ');\n\n')
                
#                 m_idx += 1
#                 layer_idx += 1
        
#         # ============ 7. Output ============
#         f.write('\t\tpcount_enable(0);\n\n')
#         f.write('\t\tputs("Output Layer Values:\\n");\n')
#         f.write('\t\tfor (int i = 0; i < OUT_DIM; i++) {\n')
#         f.write('\t\t\tputhex(out[i]);\n')
#         f.write('\t\t\tputs("\\n");\n')
#         f.write('\t\t}\n')
#         f.write('\t}\n')
#         f.write('}\n\n')
        
#         # ============ 8. Main Function ============
#         f.write('int main(void) {\n\n')
#         f.write('\tpcount_enable(0);\n\n')
#         f.write('\t' + name + '();\n\n')
#         f.write('\treturn 0;\n')
#         f.write('}\n')
    
#     return





