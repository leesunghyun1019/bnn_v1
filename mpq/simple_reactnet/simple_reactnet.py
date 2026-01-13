import torch
import torch.nn as nn
import brevitas.nn as qnn
import os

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

# ===================== Modules =====================
class LearnableBias(nn.Module):
    def __init__(self, out_chn):
        super(LearnableBias, self).__init__()
        self.bias = nn.Parameter(torch.zeros(1, out_chn, 1, 1), requires_grad=True)

    def forward(self, x):
        if hasattr(x, 'value'):
            return x.set(value=x.value + self.bias)
        return x + self.bias

class QuantPReLU(nn.Module):
    def __init__(self,num_parameters):
        super(QuantPReLU,self).__init__()
        
        self.prelu=nn.PReLU(num_parameters)
        self.quant = qnn.QuantIdentity(
            act_quant=Int8ActPerTensorFloat,
            return_quant_tensor=True
        )
        self.num_parameters=num_parameters

    def forward(self,x):
        x=self.prelu(x)
        x=self.quant(x)

        return x

class PreAddBlock(nn.Module):
    """Add 이전: RSign + BinaryConv + Shortcut"""
    
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(PreAddBlock, self).__init__()
        
        self.move0 = LearnableBias(inplanes)
        self.act = qnn.QuantIdentity(act_quant=SignedBinaryActPerTensorConst, return_quant_tensor=True)
        self.conv = qnn.QuantConv2d(
            inplanes, planes,
            kernel_size=3, stride=stride, padding=1, bias=True,
            weight_quant=BinaryWeightPerTensor,
            bias_quant=Int32Bias,
            return_quant_tensor=True,
            cache_inference_bias=True
        )
        self.add = qnn.QuantEltwiseAdd(output_quant=None, tie_input_output_quant=True, return_quant_tensor=True)
        self.downsample = downsample

    def forward(self, x):
        residual = x
        out = self.move0(x)
        out = self.act(out)
        out = self.conv(out)
        
        if self.downsample is not None:
            residual = self.downsample(x)
        
        out = self.add(out, residual)
        return out

class PostAddBlock(nn.Module):
    """Add 이후: RPReLU (move1 → prelu → move2)"""
    
    def __init__(self, planes):
        super(PostAddBlock, self).__init__()
        
        self.move1 = LearnableBias(planes)
        self.prelu = QuantPReLU(planes)
        self.move2 = LearnableBias(planes)

    def forward(self, x):
        x = self.move1(x)
        x = self.prelu(x)
        x = self.move2(x)
        return x

class BasicBlock(nn.Module):
    """PreAddBlock + PostAddBlock 조합"""
    
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        
        self.pre_add = PreAddBlock(inplanes, planes, stride, downsample)
        self.post_add = PostAddBlock(planes)

    def forward(self, x):
        x = self.pre_add(x)
        x = self.post_add(x)
        return x

class SimpleReActNet(nn.Module):
    """간단한 테스트용 네트워크: Conv → 2 Blocks → FC"""
    
    def __init__(self, num_classes=10):
        super(SimpleReActNet, self).__init__()
        
        # First Conv (Int8)
        self.conv1 = qnn.QuantConv2d(
            3, 32, kernel_size=3, stride=1, padding=1, bias=True,
            weight_quant=Int8WeightPerTensorFloat,
            bias_quant=Int32Bias,
            return_quant_tensor=True,
            cache_inference_bias = True
        )
        
        # Binary Blocks
        self.block1 = BasicBlock(32, 32, stride=1)
        self.block2 = BasicBlock(32, 64, stride=2, downsample=nn.Sequential(
            qnn.TruncAvgPool2d(kernel_size=2, stride=2),
            qnn.QuantConv2d(
                32, 64, kernel_size=1, bias=True,
                weight_quant=Int8WeightPerTensorFloat,
                bias_quant=Int32Bias,
                return_quant_tensor=True,
                cache_inference_bias = True
            )
        ))
        
        # Classifier
        self.avgpool= qnn.TruncAdaptiveAvgPool2d((1,1))
        self.fc = qnn.QuantLinear(
            64, 
            num_classes,
            bias=True,
            weight_quant=Int8WeightPerTensorFloat,
            bias_quant=Int32Bias,
            return_quant_tensor=True,
            cache_inference_bias = True)

    def forward(self, x):
        x = self.conv1(x)
        
        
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
EPOCHS = 3
LEARNING_RATE = 0.001
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

net= SimpleReActNet(num_classes=10)

common.create_ibex_qnn(net,name,device=device,
            BATCH_SIZE=BATCH_SIZE,
            epochs=EPOCHS,
            lr=LEARNING_RATE
            )
