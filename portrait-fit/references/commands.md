# 运行与恢复

## 本机入口

在 Skill 根目录运行 `python -B scripts/portrait.py doctor`。它检查依赖、通用头模、表情方向包、检测器、可选人像分割资源和 Blender。单项帮助可用 `python -B scripts/portrait.py check --help`。正常调用的标准输出为一条 UTF-8 JSON 记录。检查退出码和 `ok`，不能因磁盘上存在旧文件就宣布本次完成。

优先使用已配置的独立环境。可显式传 `--lab`、`--blender`，或设置 `PORTRAIT_FIT_LAB`、`BLENDER_EXE`。本机配置在 `runtime.json`。运行环境移到另一台机器后重建虚拟环境，勿复制 venv。仅在明确准备依赖时运行下面的安装命令，正常拟合无需联网。

```powershell
py -3.13 -B scripts/prepare_runtime.py --lab "D:\PortraitFit-Lab" --blender "D:\Blender\blender.exe"
python -B scripts/portrait.py doctor
```

上例使用新的环境目录。安装时校验 [Google Face Landmarker 模型](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) 的 SHA-256，并通过 pip 安装固定的直接依赖。请使用 Blender 4.3.0 以上版本。本机日常建模时不上传照片。离线环境需加 `--offline --wheels 本地轮子目录 --model 本机检测器路径`。已有环境只做关联用 `--link-only`，只读核查用 `--check`。已存在的不同配置保留不动，改用明确参数或在新副本配置。

## 外观对照

已有外观可用 `look-review --project P --look Look --out CheckLook` 重新核对原件和已存外观。加 `--before Earlier` 可在同一版头模上对比两种造型。这个命令使用本机 Python 环境，无须重渲。

双击 `开始建模.cmd` 时，启动器在新工程成功后自动增加 `look --light-study`。条件允许时对取色照单独试光，保存与统一棚灯的对照。直接执行脚本时先建模，再按返回的工程版本另存外观。用法和错误恢复见[皮肤毛发与逐层比对](appearance.md)。已有依赖时可用 `--link-only --appearance` 显式准备可选分割资源。日常使用不联网，缺文件时会降级。若准备离线资源，用 `--offline --segmenter 本地模型文件`，已存在的错误文件不会被替换。

## 分派与输入

命令中的路径都从调用者当前目录解释。照片用 `--photos` 后接一个文件夹或多张照片路径，只扫描目录首层。优先用 JPEG、PNG、WebP。其余格式依赖本机解码库，浏览器能否直接显示原图还取决于浏览器。不要把两个不同的人放进同一工程。

- `new --project P --photos A` 只写全新或空的 P。第一次成功版为推荐版。确认单人时可加 `--small-faces` 尝试远景检测，输出 `window_views` 是成功对齐的局部检测照片数。没有有效观测时可能尚未创建工程。先看返回的失败原因与 `skipped`。已有 `project.json` 时再用 `status`，保护本次未完成目录。
- `status --project P` 查看 `recommended`、`adopted`、版本和中断记录。依赖具体模型的命令还会检查内容完整性。状态清单本身不代表所有文件均已重验。
- `review --project P --version v002` 只读核验已登记版本的产物与原照，输出对照页、实际分区、证据和缺失项。可省略版本号，按已采用、推荐的顺序选择。反馈需显式指定版号和 `--feedback votes.json`。匿名票据本身不能证明来自该版。神韵、软组织和表情票所对应的原照必须在生成时可用，且仍与登记摘要一致。若一份记录涉及无效原照，整份反馈将被拒绝。先查不带反馈的 `review` 输出中 `reference_check` 的缺失和变更清单，再核对票据来源。这一命令与 `status` 可使用普通本机 Python。
- `refine --project P --version v001` 从未精修的完整拟合结果创建一个精修候选，不改原照、头形大参数、原机位和历史记录。可指定 `--only eyes nose lips chin jaw` 中的一项或多项，见[神韵与辨识度](likeness.md)。输出 `likeness_review`、`refined_regions`、`gaze_views` 和 `pose_views`。
- `traits --project P --version v003 --out Audit` 用已经保存的测点在工程外新目录输出 `index.html` 和 `traits.json`。基础报告无需启动 Blender。显式要求试调外唇厚薄时可加 `--lip-study`，符合条件才写入 `lip-study.blend`，不动原件。参看[个人比例复核](traits.md)。
- `tissue --project P --version v002` 在已有的 0.2 联合精修版上增加可撤销的软组织与单张神态。父版保持不动，不会自动采用。此命令不接受新照片。缺少原件时可沿用已登记的有效观察记录，不能给同名已更改的原图放行。
- `expression --project P --version v003` 只接受已有完整软组织的自动联合版本。它读取原观察档并另存候选。升级后使用返回版号运行 `review`，默认推荐和采用版不会自动切换。已有手改、锁定或联动时不要重复运行。入口与分区见[表情说明](expression.md)。
- `check --project P --photos B` 只对当前版检查。`compare --project P --version v002 --against v001 --photos B` 以 v001 为基准。这两项冻结形状，仅评估新照片，在 `checks` 下写记录。即使没有共同有效点，也可能生成一份解释失败的报告。核对有效图、共同点数和证据种类。
- `revise --project P --version v001 --photos B` 先检查旧版再合并新证据写新候选，改动同一图片的规则时按原件校验值替换其观察。同一文件及像素完全相同的副本只留一份。若只想移除旧图，可重交原文件并设 `"exclude":["all"]`，至少留一张可用图。原图重新测量失败时先查原因。保留原版和采用指针。不要把“看看”“补一张”解释成修订。
- `capture --project P --version v001 --edited work.blend` 只接收另存副本，见[局部修形](editing.md)。
- `adopt --project P --version v002` 和 `rollback --project P --version v001` 都要有用户明确决定。它们更改采用指针，追加历史，保留所有版本。`project.json` 是采用记录的依据，`decisions.md` 是辅助日志。不按新旧时间推测“更好”。
- `export --project P --out Clean` 仅写新的独立目录，含 `head.obj`、`SOURCE.md` 和 `manifest.json`。可指定 `--version`。只导出中性头颈四边面，Y 轴向上，模型厘米。独立眼球、眉形、相机、照片和工具路径都不随 OBJ 输出。外形仍可能辨认本人。外发需另有用户指令。

完整联合拟合的 `new` 和 `revise` 默认包含软组织与逐照表情联动。使用 `--v03` 保留旧动作并跳过新增联动。`refine` 不加分区筛选时和 `tissue` 一样停在 0.3。加 `--v02` 时只保留 0.2 的五官精修。`refine --only` 从大形版重算指定 0.2 分区，不保留新增的软组织和 Motion。用 `new` 或 `revise` 只做经典大形可加 `--classic`，与 `--v02`、`--v03` 三者互斥。八项大形降级时自动跳过精修。首次默认建模若只因极端开口失败，在有足够其他清楚照片时可自动重试一次。按[表情说明](expression.md)检查 `extreme_opening`，输出跳过编号。`new`、`check`、`compare` 和 `revise` 接受 `--options`、`--group` 和 `--credit`。逐图配置见[照片说明](photos.md)。`--group` 统一覆盖逐图分组，用错会让同一活动看起来像新的拍摄。只有可靠分组时才用。建场可指定 `--resolution 900`。默认 800。求解参数 `--timeout 360` 以秒计，控制求解或单轮对齐预算，包含构建和渲染的总耗时另计。

## 可选的隐藏版本对照

建模照的 `linkage_review` 比较原快照与 0.4 联动，神态与形态分别反馈。仅建模照的投票可用带版号的 `review --feedback` 读取。补照的同名页来自检查目录，和形状检查 `blind_review` 分开。表情专项仅对目标版开关本身的联动层。`expression_status` 为 `verified` 时，已核对专项网页和数据文件的摘要。`unverified` 表示登记过但文件缺失或校验失败，停止使用这两项。`not_requested` 表示本记录没有登记专项结果，旧记录可能没有该字段。`expression_metrics` 单列隐藏 28 个测点的结果。只按 `summary.all.groups` 核算有效组，先看丢点和失败。

建模照还有两种早期 A/B。`likeness_review` 从大形看完整精修，`tissue_review` 只在已精修的模型上比较本轮软组织与逐照动作。两者使用不同的匿名 JSON 格式，均由 `review --version v003 --project P --feedback votes.json` 只读汇总。后者分开报告 snapshot 与 neutral。`depth_supported` 表示整体拍摄覆盖，软组织是否估计了前后方向要看 `tissue_depth_regions`。操作见[软组织说明](tissue.md)。

新照片上的中性形态 A/B 需明确比较两个版本。先看 `blind_review` 指向的 `review/pair.html`，再看分数。两版使用相同画幅、表情和光线，相机采用两次对齐之间的估计值。原照失效、共同机位无法投影或两版没有同时对齐时，相关照片不列入。没有可配对图时不提供 `blind_review`。另一个数值对照页按各自机位统计。两个页面解决的问题不同。

左右顺序在打开时随机确定，整轮不变。每图可按部位选择 A、B、都不像或看不出区别。揭晓后复制文字才可保留判断，刷新清空。本页不采用版本，不与用户授权等同。不同版本可能同时调整了多个部位，不能把一票解释为对某个滑杆的偏好。

## 失败后如何继续

| 现象 | 处理 |
| --- | --- |
| 无可用点 | 检查清晰度、遮挡、多人目标和方向。可用侧面稀疏标点。不要空生成通用头像 |
| 已有目录、工程不兼容 | 查 `status` 与人物路径。使用全新子目录，保留旧文件 |
| 建场或渲染中断 | 查 `unfinished_versions`。确认仍要新建、精修、追加软组织或修订时，运行 `resume --project P --version v001`，从有效检查点在同级新版本继续。接收手改若尚未写出完整形状，保留工作副本重新执行 `capture` |
| 检查中断 | 查 `unfinished_checks`。运行 `resume-check --project P --check-id 检查编号`，沿用原冻结协议。预算过短时可加大 `--timeout` 另起一次 `check`，只能算回查。已经完成的记录不能重设首次使用 |
| 校验值、软件、方向、映射或算法改变 | 不重用受影响的旧缓存。补照只检查，明确重新建模时用新目录或合规的修订 |
| 原图离线 | `head.blend` 独立可用。对照页使用原件本地链接，生成时校验。移动、替换后请重新核实校验值，避免把同名文件误当原图 |
| 没有可用基准 | 保留原因和失败记录。不要用部分解冒充成功 |

## 核对交付

`versions/vNNN/run.json` 的状态应为 `ready`，与同目录 `reopen.json` 的运行编号相同且后者 `ok` 为真。看 `review/index.html`，需要汇总时只读 `review/metrics.json` 中的计数、区域和分位数。未确认内部数据可公开前，不发送工程目录、观察记录、含人像的对照页及 Blender 成品。

