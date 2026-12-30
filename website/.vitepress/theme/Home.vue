<script setup>
import { withBase } from 'vitepress'

const guides = [
  {
    name: '安装与运行',
    icon: 'M3 4h18v16H3z M7 9l3 3-3 3 M13 15h4',
    links: [
      ['安装指南', '构建 Docker 镜像或在本机安装', '/INSTALL.html'],
      ['Qwen3 单卡示例', '用自带的测试数据运行 10 步训练', '/docs/models/qwen3.html#启动'],
    ],
  },
  {
    name: '训练与调优',
    icon: 'M2 12h5l3-8 4 16 3-8h5',
    links: [
      ['低精度训练', '在配方中启用 MXFP8、HIF8 或 W4A8', '/docs/features/quantization.html'],
      ['性能采集', '对照 CPU 和 NPU 时间线定位耗时', '/docs/profiling.html'],
    ],
  },
  {
    name: '开发与扩展',
    icon: 'M2 7l10-5 10 5-10 5z M2 12l10 5 10-5 M2 17l10 5 10-5',
    links: [
      ['项目架构', '了解训练流程与 NPU 组件如何衔接', '/ARCHITECTURE.html'],
      ['贡献指南', '运行检查和测试，提交代码或文档', '/CONTRIBUTING.html'],
    ],
  },
]
</script>

<template>
  <main class="docs-home">
    <div class="hero">
      <div>
        <h1>TorchTitan-<span>Ascend</span></h1>
        <p class="summary">在昇腾 NPU 上训练大模型</p>
        <p class="intro">
          沿用 TorchTitan 的原生 PyTorch 训练流程，通过 Python 配方配置模型、数据和分布式并行策略。
        </p>
        <div class="actions">
          <a class="primary" :href="withBase('/README.html#快速开始')">
            快速开始
            <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 12h16m-7-7 7 7-7 7" /></svg>
          </a>
          <a :href="withBase('/docs/models/README.html')">模型与配方</a>
        </div>
      </div>

      <svg class="chip" viewBox="0 0 500 340" aria-hidden="true">
        <defs>
          <linearGradient id="npu-cover" x2="1" y2="1">
            <stop stop-color="#ff6250" />
            <stop offset=".56" stop-color="#db2635" />
            <stop offset="1" stop-color="#990b23" />
          </linearGradient>
          <linearGradient id="npu-board" x2="1" y2="1">
            <stop stop-color="#727784" />
            <stop offset="1" stop-color="#252a33" />
          </linearGradient>
          <pattern id="npu-grid" width="36" height="20" patternUnits="userSpaceOnUse">
            <path d="M0 0l36 20m0-20L0 20" fill="none" stroke="currentColor" stroke-width=".55" />
          </pattern>
          <radialGradient id="npu-fade">
            <stop offset=".4" stop-color="white" />
            <stop offset="1" stop-color="white" stop-opacity="0" />
          </radialGradient>
          <mask id="npu-mask"><rect width="500" height="340" fill="url(#npu-fade)" /></mask>
          <g id="npu-traces" stroke="currentColor" fill="none" stroke-width="1.4">
            <path d="M162 147 80 101H36M181 135 89 84M200 125l-65-36V61l-38-21M219 115l-34-19V48" />
            <path d="M172 141 91 96H64M210 120l-44-25V72" stroke="#e5484b" />
            <circle cx="36" cy="101" r="3" />
            <circle cx="89" cy="84" r="3" />
            <circle cx="97" cy="40" r="3" />
            <circle cx="185" cy="48" r="3" />
            <circle cx="64" cy="96" r="2.5" fill="#e5484b" stroke="none" />
            <circle cx="166" cy="72" r="2.5" fill="#e5484b" stroke="none" />
          </g>
          <g id="npu-layer" stroke-linejoin="round">
            <path d="M100 170v11l150 83v-11z" fill="#2e333e" />
            <path d="M400 170v11l-150 83v-11z" fill="#161922" />
            <path d="M100 170l150-83 150 83-150 83z" fill="url(#npu-board)" stroke="#9097a4" />
            <path d="M115 170l135-75 135 75-135 75z" fill="none" stroke="#a3abb7" stroke-width=".8" />
          </g>
        </defs>
        <rect width="500" height="340" fill="url(#npu-grid)" mask="url(#npu-mask)" opacity=".55" />
        <use href="#npu-traces" />
        <use href="#npu-traces" transform="translate(500 0) scale(-1 1)" />
        <use href="#npu-traces" transform="translate(0 360) scale(1 -1)" />
        <use href="#npu-traces" transform="translate(500 360) scale(-1)" />
        <use href="#npu-layer" y="26" />
        <path d="M108 183l142 79 142-79v8l-142 79-142-79z" fill="#f04445" />
        <use href="#npu-layer" y="8" />
        <path d="M143 171l107 59 107-59" stroke="#ced3dc" stroke-width="15" stroke-dasharray="3 5" fill="none" />
        <path d="M135 144v24l115 64v-24z" fill="#a9162c" />
        <path d="M365 144v24l-115 64v-24z" fill="#781730" />
        <path d="M135 144l115-64 115 64-115 64z" fill="url(#npu-cover)" stroke="#ff958b" />
        <path d="M150 144l100-55 100 55-100 55z" stroke="#fff" stroke-opacity=".45" fill="none" />
        <text transform="matrix(1 .55 -1 .55 250 144)" y="12" fill="#fff" font-size="35"
              font-family="Arial, sans-serif" font-weight="bold" text-anchor="middle" letter-spacing="2">NPU</text>
      </svg>
    </div>

    <div class="guides">
      <section v-for="group in guides" :key="group.name">
        <h2>
          <svg viewBox="0 0 24 24" aria-hidden="true"><path :d="group.icon" /></svg>
          {{ group.name }}
        </h2>
        <a v-for="[title, detail, url] in group.links" :key="url" :href="withBase(url)">
          <strong>{{ title }}</strong>
          <p>{{ detail }}</p>
          <svg viewBox="0 0 24 24" aria-hidden="true"><path d="m9 6 6 6-6 6" /></svg>
        </a>
      </section>
    </div>
  </main>
</template>

<style scoped>
.docs-home {
  --accent: #c82032;
  max-width: 1216px;
  margin: 0 auto;
  padding: 0 40px 60px;
  color: var(--vp-c-text-1);
}
.dark .docs-home { --accent: #ff777c; }
.hero {
  display: grid;
  grid-template-columns: 55% 45%;
  align-items: center;
  padding: clamp(44px, 5vw, 80px) 0;
}
.hero h1 {
  font-size: clamp(38px, 5.1vw, 64px);
  font-weight: 750;
  line-height: 1.15;
  letter-spacing: -.055em;
}
.hero span, h2 svg { color: var(--accent); }
.summary {
  margin-top: 16px;
  font-size: clamp(22px, 2.5vw, 30px);
  font-weight: 600;
  line-height: 1.4;
}
.intro {
  max-width: 31em;
  color: var(--vp-c-text-2);
  font-size: 17px;
  line-height: 1.8;
  margin: 16px 0 28px;
}
.chip {
  width: 100%;
  color: #c1c6ce;
}
.dark .chip { color: #545965; }
.actions, .actions a, h2 {
  display: flex;
  align-items: center;
  gap: 12px;
}
.actions a {
  border-radius: 8px;
  border: 1px solid var(--vp-c-divider);
  padding: 0 21px;
  min-height: 44px;
  font-size: 15px;
  font-weight: 600;
}
.actions a:hover { background: var(--vp-c-bg-soft); }
.actions .primary { background: #c82032; border-color: transparent; color: white; }
.actions .primary:hover { background: #a51323; }
svg:not(.chip) {
  width: 18px;
  height: 18px;
  stroke: currentColor;
  stroke-width: 1.8;
  stroke-linecap: round;
  stroke-linejoin: round;
  fill: none;
}
.guides {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: clamp(28px, 5vw, 74px);
  border-top: 1px solid var(--vp-c-divider);
  padding-top: 36px;
}
h2 { font-size: 20px; line-height: 1.5; margin-bottom: 8px; font-weight: 650; }
h2 svg:not(.chip) { width: 23px; height: 23px; }
section a {
  display: block;
  position: relative;
  padding: 16px 22px 16px 0;
}
section a + a { border-top: 1px solid var(--vp-c-divider); }
section a p {
  margin-top: 4px;
  color: var(--vp-c-text-2);
  font-size: 14px;
  line-height: 1.6;
}
section a svg { position: absolute; right: 0; top: 20px; color: var(--vp-c-text-3); }
section a:hover, section a:hover svg { color: var(--accent); }
@media (max-width: 850px) {
  .docs-home { padding: 0 24px 32px; }
  .guides { gap: 18px; }
}
@media (max-width: 720px) {
  .hero, .guides { grid-template-columns: 1fr; }
  .hero { padding: 44px 0 12px; }
  .hero h1 { font-size: clamp(29px, 9.3vw, 50px); }
  .summary { margin-top: 10px; font-size: 21px; }
  .intro { font-size: 16px; margin: 12px 0 22px; }
  .chip { max-width: 325px; margin: 12px auto 0; }
  .actions a { padding: 0 15px; font-size: 14px; }
  .guides { padding-top: 24px; }
  h2 { margin-bottom: 0; }
}
</style>
