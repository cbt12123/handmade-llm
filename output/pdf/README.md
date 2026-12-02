# 完整教程PDF与LaTeX源码

`course-complete.pdf` 是完整合订版，纳入当前课程Markdown文档：七部分36章、运行指南、学习附录、70道练习与答案、完整规则和技能、工程附件说明与数据说明。

`course-complete.tex` 是单文件LaTeX源文档，`figures/` 保存全部引用插图，`build-manifest.json` 记录原文哈希与范围。目录、书签及正文文档引用可以跳转；代码和JSON等非Markdown附件以GitHub main分支链接保留，不把模型权重或大量评测轨迹打印成正文。

## 从源码包重新编译

1. 解压源码包，保持 `.tex` 与 `figures/` 的相对位置。
2. 使用TeX Live的XeLaTeX。本机验证版本为TeX Live 2024。
3. 当前排版使用Windows的宋体、微软雅黑和Consolas，以及TeX Live的TeX Gyre和Latin Modern Math字体。其他系统需安装适当字体并修改 `.tex` 开头的字体设置；源码包不分发系统字体。
4. 在当前目录运行 `python compile.py`。此脚本仅使用Python标准库，自动编译三轮，日志留在 `build/`，最终PDF复制到当前目录。

## 从教程Markdown重新生成

在完整项目根目录、conda base环境运行：

```powershell
python tools/build_book.py --compile
```

生成器依赖 `markdown-it-py`、`mdit-py-plugins`，编译依赖XeLaTeX；本机现有环境已具备。需要安装Python解析库时，可用：

```powershell
python -m pip install markdown-it-py==3.0.0 mdit-py-plugins==0.4.2 -i https://pypi.tuna.tsinghua.edu.cn/simple
```

最终文件写到 `output/pdf/`，编译中间文件在 `tmp/pdfs/`。修改原文后使用生成器重建，不把直接修改生成的TeX当作Markdown原文已经更新。源码包可独立编译，但只有完整项目能够重新解析全部Markdown。
