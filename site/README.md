# 教程阅读网站

网站将原有 Markdown 渲染为完整在线教程，不改写教程内容。包含七个正文部分、36 章、运行指南、附录、章节练习、参考答案、源码与实验报告，并提供完整 PDF 下载。

第一版部署在雷神 Ubuntu 的 `/home/cheng/handmade-llm-site`。局域网访问地址：`http://192.168.50.180:8080`，容器名为 `handmade-llm-tutorial`。已检查全部 60 份教程文档与 134 个源码、数据及报告页面，包含手机阅读、中文搜索与完整 PDF 下载。

## 公网发布

公网部署使用 GitHub Pages，地址为 `https://cbt12123.github.io/`。独立发布仓库为 `https://github.com/cbt12123/cbt12123.github.io`，发布分支为 `codex/site`。仓库只存放生成的静态文件、许可证与发布说明；`.nojekyll` 确保 `_astro` 等资源目录正常发布。教程新版现位于原仓库的 `main` 分支，旧版位于 `simple`。仓库链接和章节源码链接统一由 `src/lib/repository.mjs` 配置。

更新时，重新构建网站，将 `dist/` 同步到发布仓库后提交并推送，GitHub Pages 会自动发布。发布目录不要加入网站源代码、登录凭据或 PDF 排版脚本。

此前已尝试 EdgeOne，项目 `handmade-llm-tutorial` 的上传和部署成功，但其境外区域默认域名对中国大陆网络返回 401。根据官方域名访问规则，需要自定义域名才能提供稳定入口，因此本次改用无需购域名的 GitHub Pages。EdgeOne 项目保留，未继续绑定或购买域名。

## 本地开发

### 卷积交互演示

第 11 章在“单个卷积窗口”与“滑动窗口”之间插入浏览器端演示，源文件为 `src/components/ConvolutionDemo.astro`，计算与播放状态机为 `src/lib/convolution.mjs`。使用 5×5 单通道输入、3×3 不翻转的核，支持步幅、零填充、整数编辑、偏置、逐项计算与手动播放，不增加后端服务。原 Markdown 与 PDF 保留原有静态内容。

运行 `node scripts/check-convolution.mjs` 可核对独立卷积计算与状态机；`node scripts/check-convolution-browser.cjs` 检查交互及桌面、390px 和 320px 布局。后者沿用下文的 Playwright 与浏览器环境变量，`TUTORIAL_SITE_URL` 可指定实际网站。

### 其他原理交互实验

首页“边读边动手”列出所有 10 个实验。新增的广播、矩阵变换、概率抽样、梯度下降、池化、注意力、KV Cache、Agent 流程与 GPU 归约配置在 `src/lib/demo-catalog.mjs`，由 `PrincipleDemo.astro` 和 `src/lib/principle-ui.mjs` 渲染。计算函数独立放在 `src/lib/learning-models.mjs`，章节渲染器按原文标题定位插入，不修改原始 Markdown。

`node scripts/check-learning-models.mjs` 校验九类数学或流程模型。`node scripts/check-principles-browser.cjs` 检查每个演示的参数、播放暂停、边界与 1440/390/320px 布局。Agent 明示为预编排流程；GPU 明示为逻辑归约树；KV Cache 的数字仅表示每层被投影的 token 计数，不表示耗时或加速倍数。

需要 Node.js 24。进入此目录，运行：

```bash
npm ci --registry=https://registry.npmmirror.com
npm run dev
```

默认读取网站目录上一层的教程。也可以用环境变量 `COURSE_ROOT` 指定其他教程目录。构建使用锁文件固定依赖，公式在构建时由 KaTeX 渲染，搜索在构建后由 Pagefind 生成；访问时不依赖第三方 CDN。

```bash
npm run build
```

构建会检查 36 章覆盖情况、所有站内文件链接和章节锚点。检查结果写入 `dist/site-checks.json`。生成目录 `public/`、`dist/` 不作为源文件提交。

## Docker 部署

在部署目录中准备以下结构：

```text
handmade-llm-site/
├── compose.yaml            # 从 site/compose.yaml 复制
├── site/                   # 本目录的源文件与 package-lock.json
└── course/                 # 教程文件，包括 images、script、assets 与 PDF
```

在部署目录运行：

```bash
docker compose up -d --build
docker compose ps
```

默认监听主机 8080 端口。容器仅提供静态内容，无数据库或模型服务。Dockerfile 多阶段构建，不把教程运行环境装进阅读容器。运行容器设有健康检查和 `unless-stopped` 重启策略。

首次构建需获取 Node、Nginx 镜像及 npm 依赖，npm 使用 `https://registry.npmmirror.com` 镜像站。图片、公式字体和搜索文件随网站一起部署。

更新教程后，同步 `course/` 并再次构建。迁移到另一台服务器时可以复制该目录重新构建，或者用 `docker save` / `docker load` 迁移 `handmade-llm-tutorial:local` 镜像。

## 发布范围

构建读取正文目录、附录及 assets、data 中的 Markdown；公开图片、参考代码、文本数据和小型实验报告。模型权重、运行时数据库、知识索引、Git 元数据、PDF 排版脚本与源文件不发布。

访问记忆只保存在读者浏览器的 localStorage 中，无登录。局域网 HTTP 的代码复制兼容浏览器复制接口受限的情况。在线查看源码不表示在浏览器中执行 Python 或 GPU 实验。

## 浏览器检查

可使用已安装的 Playwright 和 Chromium/Chrome 检查实际部署。默认检查局域网地址；通过环境变量指定模块、浏览器和目标地址。

```bash
node scripts/browser-check.cjs
```

覆盖中文搜索、36 章桌面与手机渲染、图片放大、代码复制、阅读位置恢复、练习答案展开、源码查看和 PDF 下载。截图与报告写入不提交的 `qa/`。
