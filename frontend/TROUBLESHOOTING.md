# 前端空白页面 - 故障排除指南

## 常见原因及解决方案

### 1. 依赖未安装

**症状**: 页面空白，控制台显示模块找不到错误

**解决**:
```bash
cd frontend
npm install
```

### 2. 端口被占用

**症状**: Vite 启动失败或显示端口冲突

**解决**:
```bash
# 使用其他端口
npm run dev -- --port 3001

# 或在 vite.config.ts 中修改端口
```

### 3. 路径别名问题

**症状**: 控制台显示 "Cannot find module '@/...'"

**检查**:
- `vite.config.ts` 中的 alias 配置
- `tsconfig.json` 中的 paths 配置

### 4. React 渲染错误

**症状**: 页面空白，控制台有红色错误

**解决**:
1. 打开浏览器开发者工具 (F12)
2. 查看 Console 标签页
3. 查看错误信息

### 5. Tailwind CSS 未生效

**症状**: 页面有内容但无样式（可能看到纯 HTML）

**解决**:
- 确保 `postcss.config.js` 存在
- 确保 `src/styles/index.css` 被导入

---

## 快速诊断步骤

### 步骤 1: 检查控制台

按 `F12` 打开开发者工具，查看 Console 中是否有错误。

### 步骤 2: 检查网络请求

在 Network 标签页，刷新页面，查看是否有请求失败。

### 步骤 3: 检查元素

在 Elements 标签页，查看 `<div id="root">` 内部是否有内容。

### 步骤 4: 简化测试

创建一个最简单的测试文件：

```tsx
// src/Test.tsx
export default function Test() {
  return <div style={{ color: 'red', padding: 20 }}>测试渲染</div>;
}
```

```tsx
// src/main.tsx - 临时替换
import React from 'react'
import ReactDOM from 'react-dom/client'
import Test from './Test'

ReactDOM.createRoot(document.getElementById('root')!).render(
  <Test />
)
```

如果能显示"测试渲染"，说明基础配置正确，问题在 App.tsx 或其他组件。

---

## 已添加的修复

1. ✅ 创建了 `postcss.config.js`
2. ✅ 添加了错误边界组件 (ErrorBoundary.tsx)
3. ✅ 添加了调试脚本 (diagnose.js)
4. ✅ 在 index.html 中添加了加载指示器
5. ✅ 在 main.tsx 中添加了错误捕获

---

## 推荐操作

1. **清除缓存**:
   ```bash
   cd frontend
   rm -rf node_modules
   rm package-lock.json
   npm install
   npm run dev
   ```

2. **检查浏览器控制台**:
   - 按 F12 打开开发者工具
   - 查看 Console 中的红色错误
   - 截图发送给我

3. **尝试简化启动**:
   修改 `src/main.tsx` 为最简单的版本，逐步添加功能定位问题。

---

## 如果仍有问题

请提供以下信息：
1. 浏览器控制台截图
2. 终端输出内容
3. 浏览器版本
