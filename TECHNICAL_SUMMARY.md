# Web 端实时光线追踪渲染引擎技术摘要

> 基于 **Three.js + WebGPU + WebGL2 + TypeScript + Vite** 实现的浏览器端多管线实时光线追踪原型系统，支持 **1:1 真实比例室外园区（`305m × 37.9m × 286m`）** 与室内工坊场景无缝切换、glTF/GLB 动态导入、物体交互变换及实时性能遥测。

---

## 1. 系统总体架构

由于现代浏览器尚未开放底层硬件 RT Core 与 DLSS/Tensor Core 原生接口，本项目采用**双画布（Dual-Canvas）+ 软件 BVH 加速结构**架构，在同一页面实现 **5 条渲染管线** 的零延迟实时切换：

- **底层 `#viewport-webgpu`**：原生 WebGPU 延迟管线，承载 **混合光追（Hybrid RT）**、**DDGI 光照探针**、**Lumen Lite 屏幕探针** 三套 WebGPU 计算管线。
- **顶层 `#viewport`（透明叠加 WebGL2）**：负责 **传统光栅化（Raster）**、**WebGL2 路径追踪（Path Tracing）**，同时在 WebGPU 模式下叠加 Three.js `OrbitControls` 与 `TransformControls` 3D Gizmo 交互层。

```mermaid
flowchart LR
  Scene["Three.js 场景 / glTF 导入"] --> BVH["单根 SAH BVH 构建 (three-mesh-bvh)"]
  BVH --> WebGLPack["WebGL2 DataTexture + Albedo Atlas"]
  BVH --> WebGPUPack["WebGPU StorageBuffer (32B BVHNode / 48B Vertex)"]

  WebGLPack --> PT["WebGL2 路径追踪 + 3-MRT G-Buffer"]
  PT --> GLSVGF["WebGL2 SVGF 时空降噪"]
  GLSVGF --> GLPost["SMAA 1x / FXAA 3.11 + FSR 1.0 (EASU+RCAS)"]

  WebGPUPack --> GBuf["Stage 1: 硬件 G-Buffer (3 MRT = 32B/sample + Specular AA)"]
  GBuf --> GI["Stage 2: RT Shadow/AO/GI/Spec 或 DDGI / Lumen Lite"]
  GI --> GPUSVGF["Stage 3: FP32-History SVGF Compute"]
  GPUSVGF --> Comp["Stage 4: GGX PBR 合成 + 双边上采样 + ACES"]
  Comp --> UpAA["Stage 5: TSR / FSR 1.0 / Half-Res RT + TAA/SMAA/FXAA + RCAS"]
```

---

## 2. 场景与 BVH 加速结构

- **几何与材质打包**（[SceneBVHBuilder.ts](src/bvh/SceneBVHBuilder.ts)、[WebGPUScenePacker.ts](src/bvh/WebGPUScenePacker.ts)）：
  - 使用 `StaticGeometryGenerator` 合并静态/动态网格，先从 `groups` 提取逐顶点 `materialIndex`，随后 `clearGroups()` 确保 `three-mesh-bvh` 构建**单根 SAH BVH**（`campus_park.glb` 约 64.9k 三角面，构建耗时约 `98–115 ms`）。
  - WebGPU 端采用紧凑对齐布局：**32 字节 `BVHNode`**（AABB + 子节点/图元索引）、**48 字节 `Vertex`**、**`MaterialData` StorageBuffer**，并将所有材质漫反射贴图动态打包进单张 **Albedo Atlas**，规避 WebGPU 绑定槽上限。
- **WebGPU 32 字节 G-Buffer 约束优化**（[gbufferShader.ts](src/renderers/hybrid/shaders/gbufferShader.ts)）：
  - 严格控制在基础 WebGPU `maxColorAttachmentBytesPerSample = 32` 上限内：`posDepth (rgba32float, 16B)` + `normalRough (rgba16float, 8B)` + `albedoMat (rgba16float, 8B)`；`metalness` 与 `emissive` 由后续着色器通过 `matIdx` 直接查询材质 StorageBuffer。

---

## 3. 五条渲染管线对比

| 渲染管线 | 核心技术路线 | 光照特性 | 优势与适用场景 |
| :--- | :--- | :--- | :--- |
| **1. 光栅化（Raster）** | Three.js WebGL2 前向渲染 + 程序化天空盒 IBL | 阴影贴图 + 环境反射 | 基准参照、交互编辑极速预览 |
| **2. 路径追踪（Path Tracing）** | WebGL2 蒙特卡洛路径追踪 + Albedo 解调 + SVGF | 物理精确多弹射 GI / 软阴影 / AO / 焦散近似 | 离线/准实时真值参考，收敛后画质上限最高 |
| **3. 混合光追（WebGPU Hybrid）** | 1 Draw Call G-Buffer + 4 个独立 RT Compute Pass + SVGF | 可独立开关 RT 软阴影、RT AO、RT GI、RT 镜面反射 | 兼顾实时高帧率（85–145 FPS）与真实光追光影 |
| **4. DDGI 光照探针** | 3D 探针网格 + 八面体 Irradiance/Visibility 纹理 + 探针重定位 | 无限弹射漫反射 GI + Chebyshev 切比雪夫防漏光，可零像素级 RT 运行 | 室外大尺度场景超低开销稳定 GI |
| **5. Lumen Lite 屏幕探针** | 屏幕空间 Tile 探针 + SSRT/BVH 混合追踪 + SH 投影与时序聚集 | 兼顾近景细节与多弹射间接光，支持纯 SSRT（0 BVH）模式 | 现代引擎级动态低成本全局光照方案 |

---

## 4. 采样与 SVGF 实时降噪

针对 1–2 spp 实时光追噪点收敛慢的问题，在 WebGL2 与 WebGPU 双端实现了完整的 **SVGF（Spatiotemporal Variance-Guided Filtering）** 降噪管线（[svgfComputeShaders.ts](src/renderers/hybrid/shaders/svgfComputeShaders.ts)、[svgfShaders.ts](src/renderers/pathtrace/svgfShaders.ts)）：

- **正交 2D 低差异采样**：采用双路独立 PCG Hash + **Roberts R2** 准蒙特卡洛序列，彻底替代易产生相关条纹的 1D IGN 噪声。
- **FP32 时序重投影与方差估计**：时序历史颜色与一二阶矩缓冲均升级为 **`rgba32float`**（避免 FP16 暗部量化停滞），支持 `maxHistory = 512` 长时间累积；静止时采用精确同像素采样消除半分辨率双线性漂移，移动时通过深度/法线/3D 平面距离/材质 ID 联合校验拒绝遮挡失效像素。
- **方差引导 À-Trous 小波滤波**：多轮步长 `1, 2, 4, 8, 16` 边缘感知滤波，结合静止自适应锐化收敛（高历史帧自动收紧空间核），并配合 **Joint Bilateral Upsample** 将 0.5× 光追通道无渗色上采样回全分辨率。

---

## 5. 实时超分辨率与全管线抗锯齿

为解决高分辨率实时光追带宽瓶颈与延迟渲染/超分场景下的锯齿闪烁，系统解耦设计了**超分辨率**与**抗锯齿**双控制体系（[upscaleShaders.ts](src/renderers/hybrid/shaders/upscaleShaders.ts)、[WebGPUHybridRenderer.ts](src/renderers/hybrid/WebGPUHybridRenderer.ts)、[PathTraceRenderer.ts](src/renderers/pathtrace/PathTraceRenderer.ts)）：

### 5.1 三种超分辨率 / 低分渲染对比方案
1. **TSR 时间超分（类 DLSS / FSR 2）**：16 帧 Halton(2,3) 亚像素抖动 + 最近深度运动矢量扩张（Closest-Depth Velocity Dilation）+ 5-tap Catmull-Rom 历史采样 + YCoCg 圆角方差裁剪 + 距离门控亚像素重构。
2. **FSR 1.0 空间超分（EASU + RCAS）**：严格遵循 AMD 官方规范，**先在低渲染分辨率执行 AA（TAA / SMAA / FXAA）再进入 12-tap 各向异性 Lanczos2 EASU 上采样**，最后施加柔和 RCAS 对比度自适应锐化，避免锯齿被放大。
3. **全分 G-Buffer + 半分全套光追（Half-Res All-RT）**：保持几何边缘与材质贴图 100% 原生清晰度，将 RT 阴影/AO/GI/镜面反射全部降至 0.5× 分辨率并通过联合双边滤波恢复。

### 5.2 五档抗锯齿方案
- **Geometric Specular AA**（默认常开）：在 G-Buffer 利用 `dpdx/dpdy` 法线方差增广粗糙度，零开销消除远处窗框与金属边角高光爆闪。
- **TAA / DLAA**：复用 TSR 管线在原生 100% 分辨率运行，同时消除几何锯齿与远处细栏杆/百叶窗时序闪烁。
- **SMAA 1x**：3-Pass 形态学抗锯齿（局部对比度边缘检测 + 16px 方向搜索 + 精确解析梯形覆盖率积分 + 邻域混合），无需外部 LUT 纹理，零拖影且建筑直线极锐利（WebGPU & WebGL2 双端支持）。
- **FXAA 3.11 Quality**：单 Pass 10 步边缘端点搜索 + 子像素混合，极低开销零拖影（WebGPU & WebGL2 双端支持）。
- **TAA + SMAA**：时序消闪烁与空间精修斜边叠加；WebGL2 路径追踪在关闭 SVGF 且原生 100% 时自动跳过后处理 AA，保留纯蒙特卡洛主光线 SSAA。

---

## 6. 关键工程排障记录

| 问题现象 | 根因分析 | 解决方案 |
| :--- | :--- | :--- |
| `Multi-root BVHs not supported` | `StaticGeometryGenerator` 保留了 geometry groups | 提取逐顶点 `materialIndex` 后调用 `clearGroups()` |
| WebGPU 混合光追黑屏无报错 | 4 个 G-Buffer MRT 合计 40B > 32B 上限导致命令缓冲静默丢弃 | 压缩至 3 MRT（32B），并监听 `device.uncapturederror` |
| 画面出现“上飘黑烟”与曲面黑纹 | 1D IGN 相关性退化 + 半分 SVGF `+0.25px` 采样偏移导致静止帧持续向上平流 + FP16 历史量化 | 改用独立 2D PCG + Roberts R2、静止同像素精确采样、SVGF 时序缓冲升级 FP32 |
| 导入 glTF 在路径追踪下颜色偏深 | CanvasTexture `SRGBColorSpace` 硬件解码后，shader 又手动 `pow(2.2)` 导致双重 Gamma | 移除 [pathTraceShader.ts](src/renderers/pathtrace/pathTraceShader.ts) 中冗余 `pow(2.2)` |
| 开启 TSR / FSR 1.0 后边缘锯齿明显 | TSR 抖动偏移符号写反（`q + jitterLow`）且 FSR 1.0 缺少前置 AA | 修正为 `q - jitterLow`、引入圆角 AABB 与 Pre-EASU AA |

---

## 7. 室外园区实测性能基准

测试环境：室外园区模型 `campus_park.glb`（`64.9k` 三角面），视口输出分辨率 `1295 × 1298`，控制台 0 报错：

| 渲染模式与超分/抗锯齿组合 | 渲染分辨率 → 输出分辨率 | 实测 FPS | 帧耗时 |
| :--- | :--- | :---: | :---: |
| WebGPU 混合光追 · 原生 100% + **TAA / DLAA** | `1295×1298` | `86–97 FPS` | `10.4–11.6 ms` |
| WebGPU 混合光追 · 原生 100% + **SMAA 1x** | `1295×1298` | `86.4 FPS` | `11.68 ms` |
| WebGPU 混合光追 · 原生 100% + **TAA + SMAA** | `1295×1298` | `84.6 FPS` | `11.85 ms` |
| WebGPU 混合光追 · **Half-Res All-RT + TAA** | `1295×1298 (RT 647×649)` | `103.3 FPS` | `9.84 ms` |
| WebGPU 混合光追 · **TSR 质量 67% + TAA + SMAA** ⭐推荐 | `867×869 → 1295×1298` | **`139.9 FPS`** | **`7.13 ms`** |
| WebGPU 混合光追 · **FSR 1.0 质量 67% + TAA** | `867×869 → 1295×1298` | `132.0 FPS` | `7.96 ms` |
| WebGPU 混合光追 · **FSR 1.0 质量 67% + SMAA 1x** | `867×869 → 1295×1298` | **`143.7 FPS`** | **`7.10 ms`** |
| WebGL2 路径追踪 · SVGF + **SMAA 1x**（原生 100%） | `1295×1298` | `33.0 FPS` | `31.8 ms` |
| WebGL2 路径追踪 · SVGF + **FXAA + FSR 1.0 (67%)** | `867×869 → 1295×1298` | **`65.0 FPS`** | **`16.7 ms`** |

---

## 8. 目录结构速览

```text
src/
├── main.ts                                 # 双画布调度、5管线切换、统一 GUI 与交互控制
├── bvh/
│   ├── SceneBVHBuilder.ts                  # WebGL2 单根 SAH BVH + Albedo Atlas 打包
│   └── WebGPUScenePacker.ts                # WebGPU 32B BVHNode / 48B Vertex StorageBuffer
├── scene/
│   ├── SceneManager.ts                     # 室外园区 / 室内工坊预设、材质与光源管理
│   ├── GltfLoader.ts                       # glTF/GLB 导入与自动归一化
│   └── SkyBoxGenerator.ts                  # 程序化晴空云层天空盒与 IBL
├── renderers/
│   ├── pathtrace/                          # WebGL2 路径追踪 + SVGF + SMAA/FXAA + FSR 1.0
│   ├── hybrid/                             # WebGPU 混合光追 + SVGF + TSR/FSR 1.0 + TAA/SMAA/FXAA
│   ├── ddgi/                               # WebGPU DDGI 3D 光照探针体
│   └── lumen/                              # WebGPU Lumen Lite 屏幕空间探针 GI
└── ui/PerfHud.ts                           # 实时性能 HUD（FPS / 帧耗时 / 分辨率缩放 / Dispatch 数）
```
