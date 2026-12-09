globalThis.executionData = {
  "lengths": [
    1024,
    2048,
    4096,
    8192,
    16384,
    32768,
    65536,
    131072,
    262144,
    524288,
    1048576
  ],
  "cacheModels": [
    {
      "name": "50B Dense",
      "layers": [
        "GQA \u00d7 16",
        "GDN \u00d7 48"
      ],
      "states": [
        {
          "main_kv_bytes": 67108864,
          "index_key_bytes": 0,
          "recurrent_state_bytes": 201326592,
          "convolution_state_bytes": 4718592
        },
        {
          "main_kv_bytes": 134217728,
          "index_key_bytes": 0,
          "recurrent_state_bytes": 201326592,
          "convolution_state_bytes": 4718592
        },
        {
          "main_kv_bytes": 268435456,
          "index_key_bytes": 0,
          "recurrent_state_bytes": 201326592,
          "convolution_state_bytes": 4718592
        },
        {
          "main_kv_bytes": 536870912,
          "index_key_bytes": 0,
          "recurrent_state_bytes": 201326592,
          "convolution_state_bytes": 4718592
        },
        {
          "main_kv_bytes": 1073741824,
          "index_key_bytes": 0,
          "recurrent_state_bytes": 201326592,
          "convolution_state_bytes": 4718592
        },
        {
          "main_kv_bytes": 2147483648,
          "index_key_bytes": 0,
          "recurrent_state_bytes": 201326592,
          "convolution_state_bytes": 4718592
        },
        {
          "main_kv_bytes": 4294967296,
          "index_key_bytes": 0,
          "recurrent_state_bytes": 201326592,
          "convolution_state_bytes": 4718592
        },
        {
          "main_kv_bytes": 8589934592,
          "index_key_bytes": 0,
          "recurrent_state_bytes": 201326592,
          "convolution_state_bytes": 4718592
        },
        {
          "main_kv_bytes": 17179869184,
          "index_key_bytes": 0,
          "recurrent_state_bytes": 201326592,
          "convolution_state_bytes": 4718592
        },
        {
          "main_kv_bytes": 34359738368,
          "index_key_bytes": 0,
          "recurrent_state_bytes": 201326592,
          "convolution_state_bytes": 4718592
        },
        {
          "main_kv_bytes": 68719476736,
          "index_key_bytes": 0,
          "recurrent_state_bytes": 201326592,
          "convolution_state_bytes": 4718592
        }
      ]
    },
    {
      "name": "500B-A40 MoE",
      "layers": [
        "DSA \u00d7 48",
        "\u5171\u4eab\u7d22\u5f15 Key \u00d7 12"
      ],
      "states": [
        {
          "main_kv_bytes": 56623104,
          "index_key_bytes": 3145728,
          "recurrent_state_bytes": 0,
          "convolution_state_bytes": 0
        },
        {
          "main_kv_bytes": 113246208,
          "index_key_bytes": 6291456,
          "recurrent_state_bytes": 0,
          "convolution_state_bytes": 0
        },
        {
          "main_kv_bytes": 226492416,
          "index_key_bytes": 12582912,
          "recurrent_state_bytes": 0,
          "convolution_state_bytes": 0
        },
        {
          "main_kv_bytes": 452984832,
          "index_key_bytes": 25165824,
          "recurrent_state_bytes": 0,
          "convolution_state_bytes": 0
        },
        {
          "main_kv_bytes": 905969664,
          "index_key_bytes": 50331648,
          "recurrent_state_bytes": 0,
          "convolution_state_bytes": 0
        },
        {
          "main_kv_bytes": 1811939328,
          "index_key_bytes": 100663296,
          "recurrent_state_bytes": 0,
          "convolution_state_bytes": 0
        },
        {
          "main_kv_bytes": 3623878656,
          "index_key_bytes": 201326592,
          "recurrent_state_bytes": 0,
          "convolution_state_bytes": 0
        },
        {
          "main_kv_bytes": 7247757312,
          "index_key_bytes": 402653184,
          "recurrent_state_bytes": 0,
          "convolution_state_bytes": 0
        },
        {
          "main_kv_bytes": 14495514624,
          "index_key_bytes": 805306368,
          "recurrent_state_bytes": 0,
          "convolution_state_bytes": 0
        },
        {
          "main_kv_bytes": 28991029248,
          "index_key_bytes": 1610612736,
          "recurrent_state_bytes": 0,
          "convolution_state_bytes": 0
        },
        {
          "main_kv_bytes": 57982058496,
          "index_key_bytes": 3221225472,
          "recurrent_state_bytes": 0,
          "convolution_state_bytes": 0
        }
      ]
    },
    {
      "name": "V4-style \u538b\u7f29\u66ff\u4ee3",
      "layers": [
        "SWA \u00d7 2",
        "CSA \u00d7 23",
        "HCA \u00d7 23"
      ],
      "states": [
        {
          "local_kv_bytes": 6291456,
          "compressed_kv_bytes": 6217728,
          "index_key_bytes": 1507328
        },
        {
          "local_kv_bytes": 6291456,
          "compressed_kv_bytes": 12435456,
          "index_key_bytes": 3014656
        },
        {
          "local_kv_bytes": 6291456,
          "compressed_kv_bytes": 24870912,
          "index_key_bytes": 6029312
        },
        {
          "local_kv_bytes": 6291456,
          "compressed_kv_bytes": 49741824,
          "index_key_bytes": 12058624
        },
        {
          "local_kv_bytes": 6291456,
          "compressed_kv_bytes": 99483648,
          "index_key_bytes": 24117248
        },
        {
          "local_kv_bytes": 6291456,
          "compressed_kv_bytes": 198967296,
          "index_key_bytes": 48234496
        },
        {
          "local_kv_bytes": 6291456,
          "compressed_kv_bytes": 397934592,
          "index_key_bytes": 96468992
        },
        {
          "local_kv_bytes": 6291456,
          "compressed_kv_bytes": 795869184,
          "index_key_bytes": 192937984
        },
        {
          "local_kv_bytes": 6291456,
          "compressed_kv_bytes": 1591738368,
          "index_key_bytes": 385875968
        },
        {
          "local_kv_bytes": 6291456,
          "compressed_kv_bytes": 3183476736,
          "index_key_bytes": 771751936
        },
        {
          "local_kv_bytes": 6291456,
          "compressed_kv_bytes": 6366953472,
          "index_key_bytes": 1543503872
        }
      ]
    }
  ],
  "weights": [
    {
      "backbone": 50416609280,
      "active": 50416609280,
      "matmul": 48887758848,
      "ngram": 80000000000
    },
    {
      "backbone": 501384950784,
      "active": 39340422144,
      "matmul": 38534381568,
      "ngram": 80000000000
    }
  ]
};
