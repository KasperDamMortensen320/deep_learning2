import torch
import torch.nn as nn
import math

class Network(nn.Module):
    def __init__(self, num_classes=2):
        super(Network, self).__init__()
        self.num_classes = num_classes

        self.features = nn.Sequential(
            our_conv2d(3, 32, kernel_size=5, padding=2),
            #nn.Conv2d(3, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            our_conv2d(32, 32, kernel_size=3, padding=1),
            #nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.MaxPool2d(2, 2),

            our_conv2d(32, 48, kernel_size=3, padding=1),
            #nn.Conv2d(32, 48, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1),
            our_conv2d(48, 48, kernel_size=3, padding=1),
            #nn.Conv2d(48, 48, kernel_size=3, padding=1),
            nn.BatchNorm2d(48),
            nn.MaxPool2d(2, 2),

            our_conv2d(48, 96, kernel_size=3, padding=1),
            #nn.Conv2d(48, 96, kernel_size=3, padding=1),
            nn.ReLU(),
            our_conv2d(96, 96, kernel_size=3, padding=1),
            #nn.Conv2d(96, 96, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            nn.MaxPool2d(2, 2),

            our_conv2d(96, 128, kernel_size=3, padding=1),
            #nn.Conv2d(96, 128, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1),
            our_conv2d(128, 128, kernel_size=3, padding=1),
            #nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.MaxPool2d(2, 2),
        )

        flattened_size = 128 * 14 * 14

        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            our_Linear(flattened_size, 128),
            #nn.Linear(flattened_size, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            our_Linear(128, self.num_classes)
            #nn.Linear(128, self.num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x
class our_conv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        self.kernel_size = kernel_size
        
        self.stride = stride
        self.padding = padding

        Kh, Kw = self.kernel_size
        self.weight = nn.Parameter(
            torch.randn(out_channels, in_channels, Kh, Kw)
        )
        self.bias = nn.Parameter(torch.randn(out_channels))
        self.unfold = nn.Unfold(
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding
        )
    def forward(self, x):
        #print("did something")
        B, C_in, H_in, W_in = x.shape
        Kh, Kw = self.kernel_size
        
        H_out = (H_in + 2 * self.padding - Kh) // self.stride + 1
        W_out = (W_in + 2 * self.padding - Kw) // self.stride + 1
        
        
        patches_col = self.unfold(x)
        
        weight_flat = self.weight.view(self.out_channels, -1)
        
        K = C_in * Kh * Kw
        patches_flat = patches_col.transpose(1, 2).reshape(B * H_out * W_out, K).T
        
        output_mat = torch.matmul(weight_flat, patches_flat)
        
        

        output_flat = output_mat.T.reshape(B, H_out * W_out, self.out_channels)
        output_flat = output_flat + self.bias 
        output = output_flat.transpose(1, 2).view(B, self.out_channels, H_out, W_out)

        return output
class our_Linear(nn.Module):
    def __init__(self, in_features, out_features, bias = True, device=None, dtype=None):
        kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(
            torch.empty((out_features, in_features), **kwargs)
        )
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, **kwargs))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        #print(x.shape)

        output = torch.matmul(x, self.weight.T)
        if self.bias is not None:
            outputbias = torch.add(output, self.bias)
            output = outputbias

        return output