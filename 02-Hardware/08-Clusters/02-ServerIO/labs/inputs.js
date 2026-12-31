const inputs = {
  "systems": [
    [
      "HGX · 同交换芯片",
      [
        0,
        1,
        2,
        3
      ],
      false
    ],
    [
      "G593 · 本地扩展槽",
      [
        4,
        5
      ],
      false
    ],
    [
      "G593 · 对侧扩展槽",
      [
        4,
        5
      ],
      true
    ]
  ],
  "loads": [
    [
      "网络接收",
      0,
      1,
      0
    ],
    [
      "host 送数",
      1,
      0,
      0
    ],
    [
      "混合输入与交换",
      0.5,
      0.5,
      2
    ]
  ],
  "heights": [
    4,
    6,
    8,
    10
  ],
  "vr": {
    "compute": 18,
    "switch": 9,
    "shelves": 4,
    "shelf_height": 3,
    "tor": 2,
    "gpu": 4,
    "upper": 10,
    "lower": 8
  },
  "gpu": [
    0,
    0,
    1,
    1,
    2,
    2,
    3,
    3
  ],
  "socket": [
    0,
    0,
    1,
    1,
    0,
    1
  ],
  "caps": [
    32,
    32,
    64,
    48,
    96,
    32,
    96
  ]
};
