import DefaultTheme from 'vitepress/theme'
import DocsHome from './Home.vue'
import './style.css'

export default {
  extends: DefaultTheme,
  enhanceApp({ app }) {
    app.component('DocsHome', DocsHome)
  }
}
