import React from 'react'
import ReactDOM from 'react-dom/client'
import { BrowserRouter } from 'react-router-dom'
import { Toaster } from 'react-hot-toast'
import App from './App'
import { ErrorBoundary } from './components/ErrorBoundary'
import './styles/index.css'

// 调试信息
console.log('=== 应用启动 ===')
console.log('环境:', import.meta.env.MODE)
console.log('Root 元素:', document.getElementById('root'))

try {
  const root = ReactDOM.createRoot(document.getElementById('root')!)
  root.render(
    <React.StrictMode>
      <ErrorBoundary>
        <BrowserRouter>
          <App />
          <Toaster
            position="top-right"
            toastOptions={{
              style: {
                background: '#1e1e2e',
                color: '#f3f4f6',
                border: '1px solid #374151',
              },
              success: {
                iconTheme: {
                  primary: '#10b981',
                  secondary: '#1e1e2e',
                },
              },
              error: {
                iconTheme: {
                  primary: '#ef4444',
                  secondary: '#1e1e2e',
                },
              },
            }}
          />
        </BrowserRouter>
      </ErrorBoundary>
    </React.StrictMode>,
  )
  console.log('✓ React 应用已挂载')
} catch (error) {
  console.error('✗ React 挂载失败:', error)
}
