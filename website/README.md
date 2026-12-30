# TorchTitan-Ascend 文档站

文档源为 GitCode 个人 fork 的 `docs/vitepress` 分支。更新仓库内现有 Markdown 即可，模型菜单跟随 [模型与配方索引](../docs/models/README.md) 的表格顺序。首页位于 `website/index.md`，导航和搜索在 `website/.vitepress/config.mjs` 中配置。

## 本地预览

在 Git 仓库根目录使用 Node.js 24 和 npm 运行以下命令。

```bash
cd website
npm ci
npm run dev
```

检查生产构建时运行 `npm run build`，再用 `npm run preview` 打开终端提示的 `/torchtitan-ascend/` 路径。构建结果位于 `website/.vitepress/dist/`。源码链接指向构建时的 Git 提交。

## 同步与发布

GitHub 镜像使用 `docs/vitepress` 作为默认分支，Pages 的发布源选择 GitHub Actions。工作流见 [pages.yml](../.github/workflows/pages.yml)。

- 向 GitCode 个人 fork 的 `docs/vitepress` 分支提交文档更新。上游的改动需先合入这个分支。
- GitHub Actions 每小时第 19 分钟（UTC）计划拉取一次公开 fork，自动复制新增的分支和标签并快进已有分支。调度可能延迟。工作流不强推、不删除远端分支。
- 文档分支更新后，工作流使用该提交重新构建并发布。需要立即同步或重新部署时，在 GitHub 的 Actions 页面选择 “Mirror GitCode and publish documentation”，点击 “Run workflow”。
- 若镜像分支产生分叉，先检查两端提交，保留需要的改动再合并。变更工作流本身时，GitHub 内置令牌可能拒绝更新工作流文件，需要有工作流写入权限的维护者同步相应提交。

GitHub 镜像仅用于发布。请勿在镜像直接修改文档，以免两端分叉。
