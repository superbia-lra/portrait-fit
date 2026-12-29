# 通用网格和语义对应

`head_v1.npz` 只含通用头颈的数值、索引、形变和标记名称。原始资源是 [MakeHuman 的 hm08 基础网格](https://github.com/makehumancommunity/makehuman/blob/master/makehuman/data/3dobjs/base.obj)。根据源文件开头的 CC0 声明及[项目许可说明](https://github.com/makehumancommunity/makehuman/blob/master/LICENSE.md)，该资产于 2020 年发布为 [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)。原作者列有 Data Collection AB、Joel Palmius 和 Jonas Hauquier。此处只使用基础网格，不含 MakeHuman 程序代码。

本项目另行截取头颈、修整并封口，设置单位、眼球中心、129 个面部对应、32 个对称形变场和 5 个逐图表情场。采用模型厘米来约定数值尺度，没有实测身高和镜头标定。控制场是平滑局部位移，数值不具有医学含义。眼球为简化球面。新增的上眼睑弧度、鼻翼高度和嘴角曲线为对称控制。眉形参考件由近正面候选点沿相机射线投到表情网格，再以重心坐标还原到中性脸。它独立于求解网格和误差统计。眉、面颊和外轮廓使用较低权重的代理点，侧面由可见轮廓复查。没有纹理、个人照片、性别分类器、人物识别特征库、FLAME 数据或第三方训练权重。

`tools/build_head.py` 对指定的 [base.obj 原件](https://raw.githubusercontent.com/makehumancommunity/makehuman/master/makehuman/data/3dobjs/base.obj) 核验 SHA-256 `8e761e6624b8f54536409135d1636da63b32486a90d4897f84e121d144f6fb4c`。先在项目根运行 `python tools/build_head.py 路径/base.obj`，再执行 `python -m pytest tests/test_head.py`。运行 Skill 时直接读取已经生成的通用资产。

`ids` 使用 [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) 的索引约定，参考[官方标记拓扑](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/modules/face_geometry/data/canonical_face_model.obj)人工对应，未复制其网格。控制点依据 `tri` 和 `bary` 重建，多数点落在指定顶点。眼睑、眉弓、鼻中线、唇缘和颏点还包含沿真实三角面边的插值。v0.1 开发时对照三组开发照片校正了这些采样位置。各点用途可查构建脚本的 bindings 和运行时的 roles、confidence。模型局部正 X 面向观察者右侧，对应人物左侧，正 Y 向上，正 Z 向前。眼睛使用外眼角 33、263 和内眼角 133、362。虹膜点 468 至 477 不参与形状或机位估计。映射是首版工程约定，尚缺独立人工逐点金标准，新增人物前应先核对投影。数值摘要用于发现误配，不能代替来源验证。

## 0.4 的表情方向

`face_units_v1.npz` 包含 Mika Suominen 创作的 [Face Units](https://github.com/naver/anny/tree/8f35dc2df1c4062fd2fae86734f9705de50c0c2b/src/anny/data/faceunits01/targets/faceunits) 里 16 个左右局部动作。NAVER Anny 的[许可说明](https://github.com/naver/anny/blob/8f35dc2df1c4062fd2fae86734f9705de50c0c2b/README.md#license)将这个资产包标为 CC0 1.0。随附 [CC0 原文](CC0-FaceUnits.txt)。本项目的 `tools/build_face_units.py` 提取当前头模顶点、换算成厘米并保留通用方向。原始 Git 对象、提交、输出摘要见 [face_units_v1.json](face_units_v1.json)。运行时按个人网格的表面距离、眼球位置和切面重新限制支持范围与幅度。没有附加第三方推理权重或个人网格。

