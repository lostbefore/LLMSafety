// 简化测试入口 - 用于排查空白页面问题
// 如果此文件能正常显示，说明基础配置正确

import React from 'react'
import ReactDOM from 'react-dom/client'

// 最简单的组件
function SimpleTest() {
  return (
    <div style={{
      minHeight: '100vh',
      background: '#0b0b12',
      color: '#fff',
      display: 'flex',
      flexDirection: 'column',
      alignItems: 'center',
      justifyContent: 'center',
      fontFamily: 'system-ui, sans-serif',
      gap: '20px',
    }}>
      <h1 style={{ color: '#0ea5e9' }}>✓ 基础渲染正常</h1>
      <p>如果看到此页面，说明 React 和基础样式工作正常。</p>
      <p>问题可能在 App.tsx 或路由配置中。</p>
      <button
        onClick={() => window.location.reload()}
        style={{
          padding: '12px 24px',
          background: '#0ea5e9',
          color: '#fff',
          border: 'none',
          borderRadius: '8px',
          cursor: 'pointer',
        }}
      >
        刷新页面
      </button>
    </div>
  )
}

// 检查 root 元素
const rootElement = document.getElementById('root')
if (!rootElement) {
  console.error('找不到 root 元素！')
} else {
  console.log('找到 root 元素，开始渲染...')
  ReactDOM.createRoot(rootElement).render(<SimpleTest />)
  console.log('渲染完成')
}
