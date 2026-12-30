import { execFileSync } from 'node:child_process'
import { readFileSync } from 'node:fs'
import { posix } from 'node:path'
import { fileURLToPath } from 'node:url'
import { slug } from 'github-slugger'
import { defineConfig } from 'vitepress'

const source = 'https://gitcode.com/chenrayray/torchtitan-ascend'
const revision = execFileSync('git', ['rev-parse', 'HEAD'], { encoding: 'utf8' }).trim()
const index = readFileSync(
  new URL('../../docs/models/README.md', import.meta.url), 'utf8'
)

// Follow the order and model names maintained in the recipe index.
const models = Array.from(index.matchAll(/^\| \[([^\]]+)\]\(([^)]+)\.md\)/gm),
  ([, text, name]) => ({ text, link: '/docs/models/' + name }))

// Keep links to documentation local. Source files open at the exact build revision.
function sourceLinks(md) {
  md.core.ruler.after('inline', 'source-links', ({ tokens, env }) => {
    for (const token of tokens) {
      for (const link of token.children || []) {
        if (link.type !== 'link_open') continue
        const href = link.attrGet('href')
        if (!href || /^(?:[a-z]+:|#|\/)/i.test(href)) continue
        const [path, suffix = ''] = href.split(/(?=[?#])/, 2)
        if (/\.(md|html)$/i.test(path) && !path.includes('.gitcode/')) continue
        const file = posix.join(posix.dirname(env.relativePath), path)
        const kind = path.endsWith('/') ? 'tree' : 'blob'
        link.attrSet('href', [source, kind, revision, file].join('/') + suffix)
      }
    }
  })
}

const base = '/torchtitan-ascend/'

export default defineConfig({
  title: 'TorchTitan-Ascend',
  description: '面向昇腾 NPU 的 TorchTitan 训练扩展文档',
  lang: 'zh-CN',
  base,
  srcDir: '..',
  vite: {
    // Markdown files above website/ must resolve the same Vue as VitePress.
    resolve: { alias: {
      'vue/server-renderer': fileURLToPath(import.meta.resolve('vue/server-renderer')),
      vue: fileURLToPath(import.meta.resolve('vue/dist/vue.runtime.esm-bundler.js'))
    } }
  },
  srcExclude: ['website/node_modules/**', 'website/README.md', 'website/.vitepress/**'],
  rewrites: { 'website/index.md': 'index.md' },
  head: [['link', { rel: 'icon', href: base + 'chip.svg' }]],
  markdown: {
    anchor: { slugify: slug },
    config: sourceLinks
  },
  themeConfig: {
    logo: '/chip.svg',
    nav: [
      { text: '指南', link: '/README', activeMatch: '^/(README|INSTALL)' },
      { text: '模型与配方', link: '/docs/models/README', activeMatch: '^/docs/models/' },
      { text: '参与贡献', link: '/CONTRIBUTING' },
      { text: 'GitCode', link: source }
    ],
    sidebar: [
      { text: '入门', items: [
        { text: '项目介绍与快速开始', link: '/README' },
        { text: '安装指南', link: '/INSTALL' },
        { text: '训练配方', link: '/torchtitan_ascend_recipes/README' }
      ] },
      { text: '模型与配方', collapsed: true, items: [
        { text: '模型索引', link: '/docs/models/README' }, ...models
      ] },
      { text: '训练与调优', collapsed: false, items: [
        { text: '低精度训练', link: '/docs/features/quantization' },
        { text: 'W4A8 量化感知训练', link: '/docs/features/w4a8' },
        { text: '词表并行', link: '/docs/features/vocab_parallel' },
        { text: 'Op Replay 与 SwapCore', link: '/docs/features/op_replay' },
        { text: '性能采集', link: '/docs/profiling' },
        { text: 'TorchFT 容错训练', link: '/torchtitan_ascend/experiments/torchft/README' }
      ] },
      { text: '开发与维护', collapsed: false, items: [
        { text: '项目架构', link: '/ARCHITECTURE' },
        { text: '贡献指南', link: '/CONTRIBUTING' },
        { text: '开发规范', link: '/AGENTS' },
        { text: '测试指南', link: '/tests/README' },
        { text: '持续集成', link: '/ci/OVERVIEW.zh' },
        { text: '运行时补丁', link: '/torchtitan_ascend/patches/README' },
        { text: '构建补丁', link: '/fixes/README' },
        { text: '维护策略', link: '/docs/maintenance' }
      ] },
      { text: 'English', collapsed: true, items: [
        { text: 'Overview', link: '/README.en' },
        { text: 'Installation', link: '/INSTALL.en' },
        { text: 'CI guide', link: '/ci/OVERVIEW' }
      ] }
    ],
    search: {
      provider: 'local',
      options: { translations: {
        button: { buttonText: '搜索文档', buttonAriaLabel: '搜索文档' },
        modal: {
          noResultsText: '未找到结果', resetButtonTitle: '清空搜索', displayDetails: '显示详情',
          footer: { selectText: '确认', navigateText: '切换', closeText: '关闭' }
        }
      } }
    },
    outline: { level: [2, 3], label: '本页目录' },
    docFooter: { prev: '上一篇', next: '下一篇' },
    sidebarMenuLabel: '目录',
    returnToTopLabel: '返回顶部',
    darkModeSwitchLabel: '外观',
    footer: { message: 'TorchTitan-Ascend · 社区文档镜像' }
  }
})
