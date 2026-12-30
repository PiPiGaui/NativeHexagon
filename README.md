# NativeHexagon

**在 UniXNU 上，让原生 Core ML 应用通过虚拟 Apple Neural Engine 接口调用高通 Hexagon。**

NativeHexagon 从 [Y700 的 R175m 版本](https://github.com/PiPiGaui/UniXNU-baldur/tree/c6d5e64be9fa943d23234dba99f59416b5966436) 独立出来。目标是让不同骁龙设备共用模型解析、图调度和算子代码。首版保留原文件名、许可标记和接口，方便与[真机验证记录](https://github.com/PiPiGaui/UniXNU-baldur/blob/c6d5e64be9fa943d23234dba99f59416b5966436/records/2026-12-27-r175m.md)逐项对照。

## 一次推理经过哪些组件

1. Core ML 选择 ANE 时，系统的私有虚拟客户端向 [BaldurVirtAne](package/NativeANE/BaldurVirtAne.cpp) 提交请求。该接口已在 macOS 27.3 上验证，其他系统版本需要核对协议。
2. [baldur-aned](package/NativeANE/baldur_aned.mm) 解析 MIL、选择模型函数、安排算子，并通过 IOSurface 传递输入和输出。
3. [libcdsprpc](scripts/libcdsprpc.c) 通过设备的 CDSP 服务调用 [Hexagon 算子](package/QcomHtp)。完整模型仍可能同时使用 CPU 和 HTP。

## 硬件支持

两款平板共用一套 macOS 用户态程序。连接 CDSP 时，FastRPC 库根据[固件返回的设备标识](package/QcomCdsp/HexagonTarget.h)选择协议和 DSP 模块。各设备仓库负责固件加载、CDSP 启动、SMMU 映射和 XNU 集成，需提供兼容的 [BaldurCdsp 接口](package/QcomCdsp/BaldurCdspAbi.h)。

| 设备 | Hexagon | CDSP 属性 6 | 64 位打开与关闭句柄 | DMA 的 SID 起始位 | HVX 上下文 |
| --- | --- | --- | --- | --- | --- |
| 小米平板 6S Pro · SM8550 | v73 | `0x1008c73` | 0 | 32 | 4 |
| 联想 Y700 第五代 · SM8850P | v81 | `0x8081` | 8 | 56 | 8 |

- [DinnerABC 在小米平板上的实测](https://github.com/PiPiGaui/NativeHexagon/pull/1)覆盖 4 MiB DMA、单线程 XOR、FP16 ADD + ReLU 和虚拟 ANE 小图。小图在 HTP 上执行，CPU 回退为 0。完整大模型尚未验证。
- [Y700 的 R175m 实测](https://github.com/PiPiGaui/UniXNU-baldur/blob/c6d5e64be9fa943d23234dba99f59416b5966436/records/2026-12-27-r175m.md)覆盖默认 MLModel、HTP 执行和空闲释放。

以上是两个适配来源各自的实机记录。合并版本仍需双机回归。v68、v69、v75、v79 仅提供交叉编译目标。未知 CDSP 标识不会套用其他设备的通信协议。

## 构建

在装有 Xcode 命令行工具的 Mac 上，从仓库根目录构建 ARM64 用户态组件。Intel Mac 也可以交叉编译。

```sh
sh scripts/build-baldur-ane-daemon.sh
sh scripts/build-baldur-cdsp-userspace.sh
```

### 通用命名与旧版兼容

`sh scripts/build-native-ane-daemon.sh` 构建 `native-aned` 和 `native-ane-compare`。
`sh scripts/build-qcom-cdsp-userspace.sh` 沿用现有的 FastRPC 库、安装名和测试工具。
安装时只启用一份服务。使用 `package/NativeANE/org.unixnu.native-aned.plist` 前先停用旧任务，并确保对应程序已安装。旧脚本和旧服务仍可使用。

`build-qcom-htp.sh` 接受与 `build-baldur-htp.sh` 相同的参数，输出 `libqcom_htp_skel.so`。
新版加载器先查架构目录，再查根目录。同一目录优先查通用名称，只有文件缺失才尝试下一项。
旧加载器仍需旧文件名。两种新构建都导出原有和通用入口，守护进程继续使用旧 FastRPC URI 以兼容已安装的设备监听器。

使用支持 Hexagon 的 LLVM 分别构建两种架构的模块。脚本可查找 Apple Silicon 上的 Homebrew LLVM 和 LLD，也可以通过 `HEXAGON_CLANG`、`HEXAGON_LD` 和 `LLVM_READELF` 指定路径。

```sh
HEXAGON_ARCH=v73 BH_WORKERS=1 sh scripts/build-baldur-htp.sh
HEXAGON_ARCH=v81 BH_WORKERS=1 sh scripts/build-baldur-htp.sh
```

产物分别写入 `out/htp-v73/` 和 `out/htp-v81/`。默认目标为 v81，默认八线程。v73 默认单线程，最多四线程。多线程构建需将 `QURT_INCLUDE` 指向对应架构下含 `qurt_thread.h` 的目录。SDK、专有固件和模型均由使用者在本地提供。

## 在设备上验证

将各自的 `libbaldur_htp_skel.so` 放到 `/usr/local/lib/hexagon/v73/` 和 `/usr/local/lib/hexagon/v81/`。如果对应文件不存在，加载器会检查旧目录 `/usr/local/lib/hexagon/` 下的同名文件。两种布局都会核对 ELF 架构。可选的 `libggml-htp-v73.so` 或 `libggml-htp-v81.so` 仅按设备对应的文件名加载。

临时部署可设置 `NATIVE_HEXAGON_DIR` 指向模块根目录，并用 `NATIVE_HEXAGON_LIBCDSPRPC` 指定守护进程使用的动态库。外部 FastRPC shell 必须来自当前设备。

在 CDSP 就绪且没有应用占用会话时，依次运行以下命令。

```sh
out/cdsp-userspace/cdsp-smoke
out/cdsp-userspace/htp-smoke
```

确认 DMA 返回 `rw_ok=1`，HTP 报告正确的 `arch` 和 `HVX=128`，XOR 与 FP16 ADD + ReLU 都通过。

## 持续集成

[GitHub Actions](.github/workflows/macos.yml) 并行执行两项检查。

- `native` 构建五个 macOS 产物，逐一核对 ARM64 架构和签名，再在主机上用 ASan 和 UBSan 测试设备配置、HTP 算子、MIL 解析和图转换。
- `hexagon` 在 Linux 上用 LLVM 22 构建 v73 和 v81 的单线程 HVX 模块，核对目标架构和 QuRT ELF 布局。

个人仓库的推送和所有 PR 默认使用 GitHub 托管的 Intel Mac。在 Actions 中手动运行 `macOS host checks` 可在 Apple Silicon 上复测。仅当工作流位于 `UniXNU/NativeHexagon` 且由 `main` 推送触发时，才会请求组织的 `unixnu` 执行机。以上检查均不替代平板实测。

## 主机回归与可选执行路径

`bash scripts/check-ane-host.sh` 使用 ASan 和 UBSan 检查计划边界、后端、MIL 解析、降低和 HTP 参考实现。设备测试工具单独编译。运行 `bash scripts/build-ane-local.sh /absolute/output/path` 可以构建独立 Session 和计算图探针。Plan v1 后端使用调用方提供的传输回调，不要求设备提供内核直通接口。

- 默认构建不启用 HMX。v73 可设置 `BH_HMX_PROBE=1`、`BH_WORKERS=4`、`QURT_INCLUDE`、`BH_HMX_INC` 和 `BH_HMX_MC`。后两项应指向 SDK 的 HAP 头文件目录和支持 HMX 的 Qualcomm llvm-mc。v81 沿用 HVX 路径。
- HMX 路径按模块返回的能力选择 FP16 Dense 计划，较大权重按列分块。设备和主机库需要匹配。单头归一化融合仅供实验，默认关闭。只有明确设置守护进程环境变量 `NATIVE_ANE_EXPERIMENTAL_BLOCK=1` 才会尝试匹配。该路径尚未通过完整的数值误差检查。
- 独立客户端设置 `NATIVE_HEXAGON_WAIT_IDLE=1` 时，仅对指定的 User PD 创建拒绝等待最多约六秒并重试一次。推理请求不会重放。
- `ANE_REUSE_IO=1` 是比较工具的输入输出复用选项。用服务端计数确认实际执行设备，Core ML 的 CPU+ANE 配置本身无法证明命中 DSP。
