// 诊断脚本 - 检查前端常见问题
console.log('=== LLM 安全评测系统 - 前端诊断 ===\n');

// 检查 1: 确认 root 元素存在
const root = document.getElementById('root');
console.log('✓ Root 元素:', root ? '存在' : '不存在');

// 检查 2: 确认 React 是否挂载
setTimeout(() => {
  const rootChildren = document.getElementById('root')?.children.length;
  console.log('✓ Root 子元素数量:', rootChildren);

  if (rootChildren === 0) {
    console.error('✗ React 应用未渲染！可能原因：');
    console.error('  1. JavaScript 错误导致渲染失败');
    console.error('  2. 依赖未正确安装');
    console.error('  3. 路径配置问题');
  }
}, 1000);

// 检查 3: 查看是否有 JS 错误
window.onerror = (msg, url, line) => {
  console.error('✗ JavaScript 错误:', msg, 'at', url, 'line', line);
};

console.log('\n=== 诊断完成 ===');
