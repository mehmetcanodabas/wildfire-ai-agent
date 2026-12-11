import torch
import torch.nn as nn


class UpsamplingBlock(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Upsample(
                scale_factor=2,
                mode="bilinear",
                align_corners=False
            ),
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class WildfireDecoder(nn.Module):

    def __init__(self):
        super().__init__()

        self.input_projection = nn.Sequential(
            nn.Conv2d(1536, 128, kernel_size=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )

        self.up1 = UpsamplingBlock(128, 64)
        self.up2 = UpsamplingBlock(64, 32)
        self.up3 = UpsamplingBlock(32, 16)
        self.up4 = UpsamplingBlock(16, 8)

        self.output_layer = nn.Conv2d(
            8, 1, kernel_size=1
        )

    def forward(self, x):

        x = self.input_projection(x)

        x = self.up1(x)
        x = self.up2(x)
        x = self.up3(x)
        x = self.up4(x)

        x = self.output_layer(x)

        return x


if __name__ == "__main__":

    model = WildfireDecoder()
    model.eval()

    x = torch.randn(1, 1536, 32, 32)

    with torch.inference_mode():
        output = model(x)

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    print("Input shape:", x.shape)
    print("Output shape:", output.shape)
    print(f"Trainable parameters: {total_params:,}")