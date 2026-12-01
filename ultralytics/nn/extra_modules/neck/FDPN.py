'''
本文件由BiliBili：魔傀面具整理
ultralytics/cfg/models/improve/neck/*/*-(FDPN/DFFPN/AGFDPN).yaml 的架构图：ultralytics/nn/module_images/自研模块-FDPN.png 
     
ultralytics/nn/module_images/自研模块FocusFeature.png    
ultralytics/nn/module_images/自研模块-AlignmentGuidedFocusFeature.png
ultralytics/nn/module_images/自研模块-AlignmentGuidedFocusFeature.md    
ultralytics/nn/module_images/自研模块-DynamicFrequencyFocusFeature.png    
ultralytics/nn/module_images/自研模块-DynamicFrequencyFocusFeature.md
'''

import torch   
import torch.nn as nn
import torch.nn.functional as F  
     
from ultralytics.nn.modules import Conv, ADown
from ultralytics.nn.modules.conv import autopad     
     
class FocusFeature(nn.Module):
    def __init__(self, inc, kernel_sizes=(5, 7, 9, 11), e=0.5) -> None: 
        super().__init__()     
        hidc = int(inc[1] * e)     
        
        self.conv1 = nn.Sequential(     
            nn.Upsample(scale_factor=2),
            Conv(inc[0], hidc, 1)
        ) 
        self.conv2 = Conv(inc[1], hidc, 1) if e != 1 else nn.Identity() 
        self.conv3 = ADown(inc[2], hidc)
    
        self.dw_conv = nn.ModuleList(nn.Conv2d(hidc * 3, hidc * 3, kernel_size=k, padding=autopad(k), groups=hidc * 3) for k in kernel_sizes)  
        self.pw_conv = Conv(hidc * 3, hidc * 3)
        self.conv_1x1 = Conv(hidc * 3, int(hidc / e))
    
    def forward(self, x):     
        x1, x2, x3 = x
        x1 = self.conv1(x1)     
        x2 = self.conv2(x2)     
        x3 = self.conv3(x3) 
        
        x = torch.cat([x1, x2, x3], dim=1)
        feature = torch.sum(torch.stack([x] + [layer(x) for layer in self.dw_conv], dim=0), dim=0)
        feature = self.pw_conv(feature)  
  
        x = x + feature    
        return self.conv_1x1(x)     
