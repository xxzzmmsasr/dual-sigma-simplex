# 并入小组总报告

本目录包含四页正文和两页附录。正文、公式、表格和参考资料均可直接编辑，第三页的等高线图使用原始矢量 PDF。示例采用 XeLaTeX，Overleaf 中选择此编译器即可。

## 快速预览

把本目录当作独立工程，编译 `example.tex`。本地命令为 `xelatex -interaction=nonstopmode -halt-on-error example.tex`，第二次编译可更新超链接等辅助信息。

## 合并到已有中文工程

1. 将整个 `integrate/` 文件夹放在总报告主文件旁。主文档需支持中文，例如采用 `ctexart` 或 `ctexrep`。
2. 在总报告导言区补齐以下所需宏包。已经加载的包无需重复加载，若已通过 `xcolor` 的 `table` 选项加载 `colortbl`，可省略后者。可选的 `hyperref` 用于启用文献和源码链接。

```tex
\usepackage{amsmath,amssymb,graphicx,booktabs,array,tabularx,xcolor,colortbl}
```

3. 在正文中需要插入任务三的位置使用下面的代码，文件夹名最后保留斜杠。

```tex
\begingroup
\def\TaskThreeNMPath{integrate/}
\input{integrate/taskthree-insert.tex}
\endgroup
```

如果把两个文件 `taskthree-insert.tex` 和 `taskthree-scales.pdf` 直接放在主文件旁，简写为 `\input{taskthree-insert.tex}` 即可。

## 排版边界

片段在前后清页，继承主文档的页眉、页脚和连续页码。每页按 166 mm 原始宽度排版，超出可用行宽或正文高度时等比例缩小。建议在单栏正文中插入，避免放进列表或浮动环境。页面变窄时字号随之缩小。目录、章节计数、图号及文献序号均不自动改动，文中的图 1 与参考文献 [1]–[3] 是任务三内部编号。新增宏和颜色使用 `TaskThreeNM` 前缀并放在局部分组内，片段不重设主文档的页边距、文档类和 PDF 元数据。

已在 166 mm 和 140 mm 两种 A4 正文宽度下试编译，分别得到六页。窄版测试在片段前后插入主文，检查了页码、页眉和已有同名短宏的保留情况。
