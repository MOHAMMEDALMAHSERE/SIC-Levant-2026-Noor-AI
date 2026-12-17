# Model assets
| File | In ZIP | Size (bytes) | SHA-256 | Source |
|---|---|---|---|---|
| `models/noor_yoloe26n.pt` | yes | 5,529,536 | 778d37bef8bfb9ea3c3b775c0e4e3d7bbe1b7212f1ef2b110ecf1b7a0f214a84 | Zahraa's trained detector (original project) |
| `models/yoloe-26n-seg.pt` | yes | 11,710,443 | 1741c1f8da3cea47e2c01829c334a50dc0b9bbd05e685b90a3ce84fae32c8c1b | Ultralytics YOLOE-26n-seg (open vocabulary) |
| `models/noor_classes.json` | yes | 2,042 | b5bf7d88defd458989ff9c7b5c9845eef174868d2bcea0a2f99b01ce81715d9d | owner's class list + per-class thresholds |
| `models/mobileclip2_b.ts` | **no** | 253,794,476 | 35d7f213e4d75f38514e4656ad3cb91158bd33e3805d8ac349f23b186f66982f | Ultralytics / Apple MobileCLIP2-B text encoder (downloaded by ultralytics into the original project folder) |
| Depth-Anything-V2-Small, BLIP base | no (optional) | — | — | Hugging Face, downloaded on first use when `enable_depth`/`enable_blip` |
The `.pt` files are loaded by ultralytics (pickle-based): load only these files from trusted sources.
