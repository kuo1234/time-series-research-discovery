# G v1 保留組預鎖摘要

- 原機 UTC 2026-12-27T15:11:02.067184+00:00。SHA-256 `df6616ed9a3c04e5651b900e9eb14f0fc1c0156650c90b7a7eac9c19d9dd14a0`。另機 15:11:12 UTC 核摘要，當時 holdout、G2 新前向輸出皆尚未建立。時間源為兩機時鐘，未用外部時間戳服務。
- `protocol.md` `63085d57b9b36f9f5c8ba354764ca907ecd51e3441ffe7e4e9003157de17eb6c`。原型、工程組收訖摘要、環境及相依一併預鎖。G1 15101–15120，G2 15201–15220；兩極同籽，分背景、分族按規約決定，無替補。
- smoke 收訖 `177fd8c60343dcd29b8333e04866b7c10dba24fcccba4ebb82d10858d11fd66b`，dev 收訖 `df512d955b8386b291deda1d1618bcb95b19ac12d42c770528e7ff0d978a05e5`。兩者均已逐案反序重播。
- Windows AMD64、Python 3.12.0、NVIDIA GeForce RTX 3070、驅動 621.47、CUDA 12.8、torch 2.8.0+cu128、torchvision 0.23.0+cu128、open_clip_torch 3.2.0、numpy 1.26.4、scipy 1.16.3、pandas 2.3.3、safetensors 0.8.0、timm 1.0.22。執行緒限制 1、批次 8、FP32 inference、TF32 關、FP16 存欄。

|預鎖項|SHA-256|
|---|---|
|launch.py|e9bebb1bf2ea04011531d964a2331335ab0b7c6a803d663f2313ca4c5b312f49|
|audit.py|c7b91a904bdecbeb94ff25f846afec29516fff7bd2c9c1ada406ec24e92394b0|
|controls.py|866446ced5751e5daa57d17ab4a5e9428e561fad5e8ccb8d76581ffefbe6953b|
|test_gpu.py|fc47cb2e75c06687e5e3445ac9a43aa2d7ef07d2a98491d39098ab499807eb6b|
|renderer|e094cead6ac3a0bba3a764b2433219b34688133d61d85bf688bf9fa83b748bee|
|frame|276b3d28a66870ae179373a3cb4f602c1a9fe638b6f2722756e4f4e51a3b4ae9|
|weights|f65b63daa30d38e9c4afe87ebd40140cee700cf0a1091711248f512f48706840|
