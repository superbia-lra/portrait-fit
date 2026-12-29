# Portrait Fit · 照片到 Blender 静态头模

用同一人的几张生活照生成可继续雕刻的头颈初稿。打开本地对照页，在同一个机位看原照、灰模、皮肤和完整发型，分辨脸型、表情和造型各自造成的差异。

**0.5 结项版 · 2026-12-29**　目前能保留一部分个人特征，按项目自评约为 **L2**。部分视角接近 L3，尚未通过熟人盲测。适合做雕刻底稿和逐项纠偏，距离跨角度稳定认人、照片级外观和可动画角色还有明显差距。

[下载独立 Skill 包](https://github.com/superbia-lra/portrait-fit/raw/refs/heads/main/download/portrait-fit-v0.5.zip) · [校验值](download/portrait-fit-v0.5.zip.sha256) · [完整进度与失败案例](portrait-fit/references/progress.md) · [Skill 入口](portrait-fit/SKILL.md)

## 能拿到什么

| 文件 | 能做的事 | 打开时先看哪里 |
| --- | --- | --- |
| `head.blend` | 编辑中性头颈，检查局部形态键和逐照表情 | 先去掉发型的影响，比较眼睑、鼻翼、嘴角和下颌 |
| `look.blend` | 单独查看皮肤、虹膜、眉睫、发丝及可选胡须 | 核对发际和视线。后脑、毛孔、部分细纹与牙列由程序补全 |
| `index.html` | 离线分层、滑动对比、查看测点和试光 | 区分拟合照与留作检查的照片，保留原图在本机的路径 |
| `head.obj` | 用 `export` 导出中性四边面头颈 | 只导出几何，不含毛发、眼球、照片或表演绑定 |

外观阶段共检查 **7 人、45 张不同照片**，其中 24 张用于建模，21 张只用于对齐与复核。三张生活照的一个完整案例生成了中性工程和独立外观。笑起来时下眼睑偏平、唇缝开度失真、胡须过于整齐等问题仍然可见。测点误差不能换算成人物相似度。

## 在 Windows 上使用

验证环境为 Windows x64、CPython 3.13 和 Blender 5.3.1。安装脚本要求 Blender 4.3 或更高版本。其他平台未做完整验证。

1. 下载上方的独立 ZIP，解压得到 `portrait-fit` 文件夹。要让 Codex 发现它，把该文件夹放在 `$HOME\.codex\skills\`，使用自定义 `CODEX_HOME` 时放到对应的 `skills` 下。已有同名安装时先保留原来的配置与工作副本。也可以在任意独立目录直接运行。
2. 从包含 `SKILL.md` 的目录打开 PowerShell，按实际位置修改下面的 Blender 路径。第一次准备会安装独立的 Python 依赖并下载通用检测与分割模型。运行目录请放在 Skill 文件夹外。
3. 环境检查通过后，双击 `开始建模.cmd` 选择同一个人的照片文件夹，或在新的 Codex 会话里使用下方示例。启动器把新工程和同名的 `-look` 外观目录放到运行目录下的 `portraits` 中。

```powershell
$lab = Join-Path $HOME "PortraitFit-Runtime"
$blender = "D:\Blender\blender.exe"
py -3.13 -B scripts/prepare_runtime.py --lab $lab --blender $blender --appearance
py -3.13 -B scripts/portrait.py doctor
```

双击入口会调用 `python`。如果只有 `py` 可用，可以在上述目录运行 `py -3.13 -B scripts/start.py --appearance`。离线安装、缺少分割模型时的降级方式与其他命令见[运行手册](portrait-fit/references/commands.md)。

> 用 $portrait-fit 把这个文件夹里同一个人的照片做成可编辑的中性头模，另存一份带皮肤毛发的外观。给我看原照和模型的同机位对照，指出哪些地方最不像，哪些只能靠推测。

建议用清晰的正面、斜侧面和侧面照。缺角度时仍可尝试。另一场拍摄的照片可以先留出，完成后用 `check` 固定头形复核。照片过少或角度单一时，未拍到的深度和背面主要依赖通用形状。详见[选照片](portrait-fit/references/photos.md)、[复核表情](portrait-fit/references/expression.md)、[比较外观](portrait-fit/references/appearance.md)和[手改与回退](portrait-fit/references/editing.md)。

## 数据与来源

日常拟合和渲染在本机完成。请使用有权处理的照片。项目记录、导出的网格、贴图及对照页都可能暴露人物外貌或本机路径，请在仓库外保存。公开包只包含通用资源和代码，不含真人照片、个人模型、训练权重或本机配置。

通用头颈来自 MakeHuman hm08，局部表情方向来自 Mika Suominen 的 Face Units。随包保留[来源、变换记录和许可](portrait-fit/assets/ORIGIN.md)与 [CC0 文本](portrait-fit/assets/CC0-FaceUnits.txt)。模型检测与分割资源在安装时单独取得。未对项目自有代码另行指定开源许可证。

## 从源码检查

仓库里的 `portrait-fit/` 与独立包的同名目录一致。使用解压包时不需要开发工具。源码测试使用安装了 [Python 依赖](portrait-fit/requirements.txt) 的环境，另需 pytest，部分界面和场景检查使用 Node.js 和 `BLENDER_EXE`。历史版本归档未随仓库分发，相关回退测试会跳过。测试不需要真人照片。

```powershell
$env:BLENDER_EXE = "D:\Blender\blender.exe"
python -B -m pytest -q tests
python -B tools/package_skill.py
Get-FileHash -Algorithm SHA256 .\dist\portrait-fit-v0.5.zip
```

如需核对通用资产，可用[来源说明](portrait-fit/assets/ORIGIN.md)中的原始 `base.obj` 和对应提交下原样保存的 `faceunits` 目录执行以下命令。保留原始换行。构建器会检查源文件标识，默认建模直接读取包内的数值资产。

```powershell
python -B tools/build_head.py .\base.obj --output .\dist\head_v1.npz
python -B tools/build_face_units.py .\base.obj .\faceunits --out .\dist\check-units
```
