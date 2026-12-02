# MetaX CI 镜像更新（2026-12-02）

CI 使用 `harbor.baai.ac.cn/flagos-dev/transformer-engine-fl:v2.17.0-metax-ci-20261202`，摘要为 `sha256:bde4f4ca503284adae3a5f9a1328df1b6fa659af0f539736793a719d672221c9`。

运行环境为 MACA 3.8.1.3 Runtime、Python 3.12、Torch 2.10、原生 Triton 3.6.0，以及 MetaX TE `2.13.0+b8a251b9.maca3.8.0.0.torch2.10`。厂商 wheel 单独安装在 `/opt/metax-te`，CI Python 环境为 `/opt/te-check`。Dockerfile 使用固定 Runtime 摘要及 wheel SHA-256，保留 Runtime 自带的平台依赖，补齐通用 CI 依赖、`python3-config` 和 cu-bridge 编译入口。默认调度顺序仍为 FlagOS → Vendor → Reference。

## 为什么增加 GroupedLinear ignore

此前完整 fallback CI 在 `6411b605` 上的 Unit 结果为 2720 通过、5 失败、1999 跳过；ONNX、Debug、Distributed 和 MCore 退出码均为 0。5 项失败来自 GroupedLinear 精度比较。

测试对输出求和后反向，每组的偏置梯度应等于该组 token 数。复测捕获到分组长度为 92 时，部分梯度为 64；长度为 262 时，部分值为 256。直接调用 MetaX 原生 wheel 的 GroupedLinear、不经过 TE-FL 调度，也在 200 次 BF16 前后向中的第 14 次复现了 64 个错误元素。具体原生 kernel 或同步根因仍未隔离。

失败的参数和元素位置会漂移，同类错误也在 FP32 复测中出现。因此仅在 `pytorch_unit` 隔离 `bias=True、recipe=None、batch=1、num_gemms=6` 的 FP16/BF16/FP32 参数族，共 24 个组合。其余 GroupedLinear 参数保持执行。由 MetaX TE 维护方修复原生 dbias 路径并重复验证该参数族后恢复。

Vendor 返回错误数值时未抛异常，精度断言在算子调用后触发，自动 fallback 不会因此继续转到 Reference。单后端测试中因禁止回退而失败的项目，不能直接加入默认 fallback CI 的 ignore。

本地原始证据分别位于 `te-metax-ci-results/te-metax-maca38-full-6411b605-20261202` 和 `te-metax-ci-results/te-metax-groupedlinear-diagnosis-20261202`。另行启动的单后端双路 CI 使用原测试计划，不受本分支新增 ignore 影响。

## 构建与使用

从仓库根目录执行：

```bash
docker build -f docker/metax/Dockerfile \
  --build-arg VCS_REF="$(git rev-parse HEAD)" \
  --build-arg BUILD_DATE="$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
  -t transformer-engine-fl:metax-ci-local .
```

Dockerfile 从当前源码安装 TE-FL，CI setup 再安装当次 checkout。已发布镜像在本次代码更新前封装，其完整 CI 基线及已知问题见镜像内 `/opt/te-image/`；本分支的 Dockerfile 是从 Runtime 重新构建环境的配方。
