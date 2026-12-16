const SCALING_MODELS = {
  "50b": {
    "name": "LLMSys-50B",
    "structure": "GDN × 3 → Gated GQA，重复 16 组 → Dense SwiGLU",
    "backbone": 50416609280,
    "active": 50416609280,
    "table": 80000000000,
    "lookupElements": 2048,
    "complete": 130416609280,
    "matrix": 48887758848,
    "trainW01": 299785915378805860466688,
    "rolloutPrefill": 1560895033442304,
    "rolloutDecode": 6641691279728640,
    "policyPass": 24690403584245760,
    "agentCold": 8460429608847360,
    "agentColdInputs": 81920,
    "agentWarmInputs": 45056
  },
  "500b": {
    "name": "LLMSys-500B-A40",
    "structure": "48 层 DSA → Router → 16/256 路由专家 + 1 共享专家",
    "backbone": 501384950784,
    "active": 39340422144,
    "table": 80000000000,
    "lookupElements": 2048,
    "complete": 581384950784,
    "matrix": 38534381568,
    "trainW01": 242984779767344365830144,
    "rolloutPrefill": 1270970748764160,
    "rolloutDecode": 5986831464136704,
    "policyPass": 19954779102904320,
    "agentCold": 6971201153925120,
    "agentColdInputs": 81920,
    "agentWarmInputs": 45056
  }
};
