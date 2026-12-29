"""Static, script-free, anonymous-with-respect-to-filenames local report."""
from html import escape

from . import METRICS, FIELDS


_DIRECTION = dict(matching="同向",opposite="反向",generic="仍近底模",mixed="不一致",
                  near="原照近底模",weak="不足两组",missing="无共见点")
_RESIDUAL = dict(high="持续偏大",low="持续偏小",near="接近",mixed="各组有别",
                 weak="仅供观察",missing="未评")
_WHY = dict(oblique="偏航超过 25°",coverage="缺少共同可见点或图像过小",duplicate_source="重复来源",
            ineligible_source="不适合量取",source_conflict="同源标注有冲突",not_aligned="未对齐")
_STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f5f4ee;color:#1b3637;font:16px/1.7 system-ui,'Microsoft YaHei',sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1150px;margin:auto;padding:44px 4vw 72px}header{border-bottom:2px solid #184940;margin-bottom:23px}
h1{font-size:clamp(26px,4vw,41px);margin:.25em 0 0;letter-spacing:.02em}
small,footer{color:#456462;font-size:14px}.eyebrow{font-size:12px;font-weight:700;letter-spacing:.15em;color:#056657}
p{margin:9px 0 18px}h2{font-size:19px;margin:32px 0 9px}
aside{padding:16px 21px;background:#153d3b;color:#fff;border-radius:9px}
aside b{color:#a6e3cc}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;background:#fff}
th,td{padding:11px 12px;text-align:right;border-bottom:1px solid #e0e8e2}
th{color:#355a57;font-size:14px;background:#e4ede7}td:first-child,th:first-child{text-align:left}
.strong{color:#006859;font-weight:700}.warn{color:#9b451c;font-weight:700}.dim{color:#61706b}
a{color:#164e4e;text-decoration-thickness:1px;text-underline-offset:4px}
summary{font-weight:600;padding:13px 0;cursor:pointer}summary small{font-weight:400;margin-left:14px}
details{border-bottom:1px solid #cad7cf}details:target{background:#ecf3ec}details p{color:#355651}
details td,details th{padding:7px 12px;font-size:14px}footer{margin-top:27px}b{font-weight:650}
@media(max-width:650px){main{padding:22px 16px}th,td{padding:8px 10px}td:first-child,th:first-child{position:sticky;left:0;background:#eef4ee}summary small{display:block}}
@media print{main{padding:0}td,th{padding:5px}details{break-inside:avoid}.scroll{overflow:visible}}
"""


def _num(v):
    return "—" if v is None else f"{v:.2f}"


def _numbers(row,has_tissue):
    return "".join("<td>"+_num(row.get(k) if row and (has_tissue or k!="base") else None)+"</td>" for k in FIELDS)


def _tag(word,labels):
    css = ("strong" if word in ("matching","near") else "warn"
           if word in ("high","low","opposite","generic") else "dim")
    return f"<td class='{css}'>{labels[word]}</td>"


def page(data):
    version=escape(data["version"])
    count,used=data["attempted"],data["measured"]
    tol=data["tolerance"]
    proposal=""
    if "lip_study" in data:
        s=data["lip_study"]
        if s["applied"]:
            side="减薄" if s["coefficient_cm"]<0 else "增厚"
            peak=s["peak_mm"]
            proposal=f"""<h2>另存的唇缘试调</h2><p>{s['groups']} 个拍摄组、{s['views']} 张合格照片共同支持{side}，最大位移为 {peak:.2f} 模型毫米。锁定了唇缝和嘴角。表格仍显示原版本。</p>
<p>打开同目录的 <b>lip-study.blend</b>，在中性头用 Edit 从 1 调到 0 作比较。快照保留原状，接收副本才会更新。唇妆可能干扰边缘判断。</p>"""
        else:
            reason=dict(unsupported="需要尚未手改且未锁定的 0.3 联合精修版。",
                        insufficient="有效观测不足三张或不足两个具名拍摄组。",
                        inconsistent="合格照片的变化过小或方向不同。",guard="侧缘或网格检查不支持这次试调。")
            proposal="<h2>保持原唇形</h2><p>"+reason[s["reason"]]+"</p>"
    header="<th>实拍</th><th>通用</th><th>修形前</th><th>当前形态</th><th>快照</th>"
    table=[]
    details=[]
    signals=[]
    for row in data["traits"]:
        key=row["key"]
        name,what,next_step=METRICS[key]
        trend,rest=row["direction"],row["residual"]
        n=row["known"]
        numbers=_numbers(row["mean"],data["has_tissue"])
        table.append(f"<tr><td><a href='#m-{key}'>{name}</a></td><td>{n}</td>{numbers}"
                     +_tag(trend,_DIRECTION)+_tag(rest,_RESIDUAL)+"</tr>")
        if rest in ("low","high"):
            signals.append(name+_RESIDUAL[rest])
        lines="".join("<tr><td>"+escape(v["id"])+"</td><td>"+escape(v["group"])+"</td>"
                      +_numbers(v,data["has_tissue"])+"</tr>" for v in row["values"])
        if not lines:
            lines="<tr><td colspan='7'>本项缺少可比照片</td></tr>"
        details.append(f"""<details id="m-{key}"><summary>{name}<small>{what} · 汇总采用 {row['used']} 张</small></summary>
<p>{next_step}</p><div class="scroll"><table><thead><tr><th>照片</th><th>拍摄组</th>{header}</tr></thead>
<tbody>{lines}</tbody></table></div></details>""")
    flags="、".join(signals) if signals else "没有一项在至少两个具名拍摄组中持续偏大或偏小。"
    if not used:
        flags="没有可比照片。检查原有对齐结果、角度和遮挡。"
    omit="，".join(escape(v["id"])+" "+_WHY.get(v["reason"],"不适合量取") for v in data["excluded"])
    note=("这一版已接收手改，自动层和手改合并检查，修形前留空。" if data["manual"] else
          "这一版没有软组织记录，修形前留空。" if not data["has_tissue"] else
          "修形前保留原五官精修，撤去本轮软组织。")
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>个人比例核对 · {version}</title><style>{_STYLE}</style>
<main><header><div class="eyebrow">PORTRAIT FIT　/　{version}　·　建模照复核</div>
<h1>哪些面部比例还值得细看？</h1>
<p>共 {count} 张照片，{used} 张有可比项。把每张脸的双眼外眼角间距设为 100，沿眼角连线和垂直方向量取。所有数值都是画面上的相对长度。</p></header>
<aside><b>建议先复看　</b>{flags}<br>这些差异也可能来自表情、透视或检测误差。先看原照和同机位灰模，再决定要不要动中性形态。</aside>
{proposal}<h2>同一相机与原表情下的对照</h2>
<p>通用头型只保留同机位、基础表情和原 Pose。{note}当前形态保留这些动作，快照再加该照片的 Motion。各列只计共同有效的测点。</p>
<div class="scroll"><table><thead><tr><th>测量项</th><th>具名组</th>{header}<th>相对通用头型</th><th>快照对实拍</th></tr></thead>
<tbody>{''.join(table)}</tbody></table></div>
<p><small>各拍摄组等权，组内照片取平均。每项有具名组时，未分组照片只供展开查看。若全未分组，则列均值供参考。缺少两组时不作方向判断。</small></p>
<p><small>“同向”表示每组中实拍与当前形态都比通用值大，或都比它小，且方向跨组一致。快照相对实拍的差异另算。为避免解读末位小数，差值不超过 {tol:g} 记为接近。这个界限仅用于展示。</small></p>
<h2>逐张核对</h2><p>展开测量项可查看照片编号、拍摄组和测点编号。检查单侧遮挡、浓妆和表情变化。表中的颧前与下颊只量脸内的点距。</p>
{''.join(details)}
<footer>本表排除偏航超过 25°、外眼角间距不足 36 像素或缺乏共同有效测点的角度。{'本次略去 '+omit+'。' if omit else ''}
只反映建模照中的二维比例。不能据此推断真实厚度、判断身份或计算辨识率。文件含人物形态信息，请保留在本机。</footer></main></html>"""

