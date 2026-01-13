import torch
import torch.nn as nn
import brevitas.nn as qnn

from brevitas.quant import Int8ActPerTensorFloat, Int8WeightPerTensorFloat, Uint8ActPerTensorFloat
from brevitas.core.quant import QuantType
from brevitas.core.bit_width import BitWidthImplType
from brevitas.core.scaling import ScalingImplType
from brevitas.core.stats import StatsOp
from brevitas.core.restrict_val import RestrictValueType

from brevitas.quant import SignedBinaryActPerTensorConst
from brevitas.quant.scaled_int import Int32Bias

# ===================== Quantizers =====================
class BinaryWeightPerTensor(Int8WeightPerTensorFloat):
    quant_type = QuantType.BINARY
    bit_width = 1
    bit_width_impl_type = BitWidthImplType.CONST
    scaling_impl_type = ScalingImplType.STATS
    scaling_stats_op = StatsOp.AVE
    scaling_per_output_channel = False
    narrow_range = False
    restrict_scaling_type = RestrictValueType.LOG_FP


class BasicBlock(nn.Module):

    expansion = 1

    def __init__(self,inplanes,planes,stride=1,downsample=None):
        super(BasicBlock,self).__init__()

        self.act= qnn.QuantIdentity(act_quant=SignedBinaryActPerTensorConst, return_quant_tensor=True)
        self.conv= qnn.QuantConv2d(
            inplanes, planes,
            kernel_size=3, stride=stride, padding=1, bias=True,
            weight_quant=BinaryWeightPerTensor,
            bias_quant=Int32Bias,
            return_quant_tensor=True,
            cache_inference_bias = True
        )

        self.add = qnn.QuantEltwiseAdd(output_quant=None,tie_input_output_quant=True,return_quant_tensor=True)

        self.downsample = downsample
        self.stride = stride

    def forward(self,x):

        residual = x
        out = x

        out = self.act(out)
        out = self.conv(out)

        if self.downsample is not None:
            residual = self.downsample(x)
        out = self.add(residual,out)

        return out


class SimpleXnorNet(nn.Module):
    def __init__(self, num_classes=10):
        super(SimpleXnorNet, self).__init__()
        
        # First Conv (Int8)
        self.conv1 = qnn.QuantConv2d(
            3, 32, kernel_size=3, stride=1, padding=1, bias=True,
            weight_quant=Int8WeightPerTensorFloat,
            bias_quant=Int32Bias,
            return_quant_tensor=True,
            cache_inference_bias=True
        )

        self.int8_act= qnn.QuantIdentity(
                bit_width=8, 
                return_quant_tensor=True,
                act_quant=Int8ActPerTensorFloat, 
                scaling_min_val=2e-16, 
                restrict_scaling_type=RestrictValueType.LOG_FP
            )
        
        # Binary Blocks
        self.block1 = BasicBlock(32, 32, stride=1)
        self.block2 = BasicBlock(32, 64, stride=2, downsample=qnn.QuantConv2d(
            32, 64, kernel_size=1, stride=2, bias=True,
            weight_quant=Int8WeightPerTensorFloat,
            bias_quant=Int32Bias,
            return_quant_tensor=True,
            cache_inference_bias=True
        ))
        
        # Classifier
        self.avgpool = qnn.TruncAdaptiveAvgPool2d((1, 1))
        self.fc = qnn.QuantLinear(
            64, num_classes,
            bias=True,
            weight_quant=Int8WeightPerTensorFloat,
            bias_quant=Int32Bias,
            return_quant_tensor=True,
            cache_inference_bias=True
        )

    def forward(self, x):
        x = self.conv1(x)
        x= self.int8_act(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

import init_utils
import common

name = init_utils.initialize_environment(__file__)

BATCH_SIZE = 256
EPOCHS = 30
LEARNING_RATE = 0.001
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

net=SimpleXnorNet(num_classes=10)

common.create_ibex_qnn(net,name,device=device,
            BATCH_SIZE=BATCH_SIZE,
            epochs=EPOCHS,
            lr=LEARNING_RATE
            )

