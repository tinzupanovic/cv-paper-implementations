import torch.nn as nn

ARCHITECTURE_CONFIG = [
    (7, 64, 2, 3),
    "M",
    (3, 192, 1, 1),
    "M",
    (1, 128, 1, 0),
    (3, 256, 1, 1),
    (1, 256, 1, 0),
    (3, 512, 1, 1),
    "M",
    [(1, 256, 1, 0), (3, 512, 1, 1), 4],
    (1, 512, 1, 0),
    (3, 1024, 1, 1),
    "M",
    [(1, 512, 1, 0), (3, 1024, 1, 1), 2],
    (3, 1024, 1, 1),
    (3, 1024, 2, 1),
    (3, 1024, 1, 1),
    (3, 1024, 1, 1),
]


class CNNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, **kwargs):
        super(CNNBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, **kwargs)
        self.leakyrelu = nn.LeakyReLU(0.1)

    def forward(self, x):
        return self.leakyrelu(self.conv(x))


class YOLOv1(nn.Module):
    def __init__(self, in_channels=3, *, split_size=7, num_boxes=2, num_classes=20):
        super(YOLOv1, self).__init__()
        self.architecture = ARCHITECTURE_CONFIG
        self.in_channels = in_channels
        self.darknet = self._create_conv_layers(self.architecture)
        self.split_size = split_size
        self.predictions_per_cell = num_classes + 5 * num_boxes
        self.fcs = self._create_fcs()

    def forward(self, x):
        x = self.darknet(x)
        predictions = self.fcs(x)

        return predictions.reshape(
            x.shape[0], self.split_size, self.split_size, self.predictions_per_cell
        )

    def _create_conv_layers(self, architecture):
        layers = []
        in_channels = self.in_channels

        for x in architecture:
            if type(x) is tuple:
                layers += [
                    CNNBlock(
                        in_channels,
                        x[1],
                        kernel_size=x[0],
                        stride=x[2],
                        padding=x[3],
                    )
                ]

                in_channels = x[1]

            elif type(x) is str:
                layers += [nn.MaxPool2d(kernel_size=2, stride=2)]

            elif type(x) is list:
                conv1 = x[0]
                conv2 = x[1]
                num_repeats = x[2]

                for _ in range(num_repeats):
                    layers += [
                        CNNBlock(
                            in_channels,
                            conv1[1],
                            kernel_size=conv1[0],
                            stride=conv1[2],
                            padding=conv1[3],
                        )
                    ]

                    layers += [
                        CNNBlock(
                            conv1[1],
                            conv2[1],
                            kernel_size=conv2[0],
                            stride=conv2[2],
                            padding=conv2[3],
                        )
                    ]

                    in_channels = conv2[1]

        return nn.Sequential(*layers)

    def _create_fcs(self):
        return nn.Sequential(
            nn.Flatten(),
            nn.Linear(1024 * self.split_size**2, 4096),
            nn.LeakyReLU(0.1),
            nn.Dropout(p=0.5),
            nn.Linear(4096, self.split_size**2 * self.predictions_per_cell),
        )
